"""Per-workspace orchestration, bounded conversation memory and private uploads."""
from collections import OrderedDict
import logging
import os
import threading
from uuid import uuid4
from src.config import Config, Model, AppError
from src.documents import load_bytes, digest
from src.retrieval import HybridRetriever, base_retriever
from src.workflow import AdaptiveRAGNodes, initial_state, compile_graph

log = logging.getLogger(__name__)
MAX_THREADS=20
MAX_HISTORY=6
MAX_HISTORY_CHARS=12000
MAX_UPLOADS=12
MAX_UPLOAD_CHUNKS=2500

class ConversationMemory:
    """Bounded active memory, not unbounded intermediate graph snapshots."""
    def __init__(self):
        self.threads=OrderedDict()
    def get(self,thread):
        if thread in self.threads:
            self.threads.move_to_end(thread)
        return [dict(m) for m in self.threads.get(thread,[])]
    def remember(self,thread,question,answer):
        old=self.get(thread)
        old.extend([{'role':'user','content':question[:4000]},{'role':'assistant','content':answer[:4000]}])
        old=old[-MAX_HISTORY:]
        while sum(len(m['content']) for m in old)>MAX_HISTORY_CHARS and len(old)>2:
            old=old[2:]
        self.threads[thread]=old
        self.threads.move_to_end(thread)
        while len(self.threads)>MAX_THREADS:
            self.threads.popitem(last=False)
    def clear(self,thread=None):
        if thread is None:
            self.threads.clear()
        else:
            self.threads.pop(thread,None)

class GraphBuilder:
    """Compatible run(question, thread_id=...) entry point."""
    def __init__(self,retriever,llm,graph_factory=compile_graph,external=None):
        self.nodes=AdaptiveRAGNodes(retriever,llm) if external is None else AdaptiveRAGNodes(retriever,llm,external)
        self.graph=graph_factory(self.nodes)
        self.memory=ConversationMemory()
        self.lock=threading.RLock()
    def build(self):
        return self.graph
    def run(self,question,thread_id=None,allow_external=False):
        if not isinstance(question,str) or not question.strip() or len(question)>4000:
            raise AppError('Enter a question of 1–4000 characters.')
        if thread_id is not None and (not isinstance(thread_id,str) or not 1<=len(thread_id)<=128):
            raise AppError('Invalid conversation ID.')
        with self.lock:
            history=self.memory.get(thread_id) if thread_id is not None else []
            result=self.graph.invoke(initial_state(question.strip(),history,allow_external),config={'recursion_limit':25})
            if thread_id is not None:
                self.memory.remember(thread_id,question.strip(),result['answer'])
            result['conversation_history']=self.memory.get(thread_id) if thread_id is not None else []
            # Never expose rejected drafts, raw candidates or hidden state to UI/API.
            return {k:result[k] for k in ('question','standalone_question','search_query','route','answer','answer_verified','citation_sources','status','attempts','answer_attempts','llm_calls','conversation_history') if k in result}
    def clear(self,thread_id=None):
        with self.lock:
            self.memory.clear(thread_id)

class AgenticRAG:
    def __init__(self,urls=None,model=None,retriever=None):
        self.model=model or Config.get_llm()
        if retriever is None:
            if urls is not None:
                from src.documents import load_base
                from src.retrieval import PersistentVectorStore, rerank
                from src.config import flag
                docs,self.warnings=load_base(urls)
                self.base=HybridRetriever(docs,cache=PersistentVectorStore(),ranker=rerank if flag('RAG_ENABLE_RERANK') else None)
            else:
                self.base,self.warnings=base_retriever()
        else:
            self.base,self.warnings=retriever,[]
        self.retriever=self.base
        self.uploads={}
        self.lock=threading.RLock()
        self.graph_builder=GraphBuilder(self.retriever,self.model)
        self.thread_id=str(uuid4())
    @property
    def chunk_count(self):
        return len(self.retriever.documents)
    def query(self,question,thread_id=None,allow_external=False):
        with self.lock:
            return self.graph_builder.run(question,thread_id or self.thread_id,allow_external)
    def ask(self,question):
        return self.query(question)['answer']
    def _replace_uploads(self,updated):
        chunks=[d for _, docs in updated.values() for d in docs]
        if len(chunks)>MAX_UPLOAD_CHUNKS:
            raise AppError(f'Upload corpus exceeds {MAX_UPLOAD_CHUNKS} chunks.')
        # Construct before committing; failure leaves previous corpus untouched.
        if chunks:
            all_docs=list({d.metadata['chunk_id']:d for d in [*self.base.documents,*chunks]}.values())
            retriever=HybridRetriever(all_docs,encoder=self.base.encoder,ranker=self.base.ranker,base=self.retriever)
        else:
            retriever=self.base
        with self.graph_builder.lock:
            self.graph_builder.nodes.retriever=retriever
            self.graph_builder.clear()  # Old corpus answers must not become context for the new corpus.
            self.retriever=retriever
            self.uploads=updated
    def upload(self,name,data,visual=False):
        with self.lock:
            key=digest(data)
            if key in self.uploads:
                return ['Identical file is already indexed.']
            if len(self.uploads)>=MAX_UPLOADS:
                raise AppError(f'At most {MAX_UPLOADS} uploaded files per workspace.')
            vision=Model(os.getenv('GROQ_VISION_MODEL','qwen/qwen3.8-27b')) if visual else None
            chunks,warnings=load_bytes(name,data,vision=vision)
            updated=dict(self.uploads)
            updated[key]=(chunks[0].metadata['file_name'],chunks)
            self._replace_uploads(updated)
            return warnings
    def remove_upload(self,key):
        with self.lock:
            if key in self.uploads:
                updated=dict(self.uploads); del updated[key]; self._replace_uploads(updated)
    def clear_uploads(self):
        with self.lock:
            self._replace_uploads({})
