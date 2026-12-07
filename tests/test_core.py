"""Network-free regression tests; optional real LangGraph and FAISS tests."""
import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from src.citations import normalize_citations, extract_citations, validate_citations, evidence_records
from src.documents import Document, chunk_documents, load_bytes, safe_url, digest, load_base
from src.config import ROOT, AppError
from src.retrieval import PersistentVectorStore
from src.service import GraphBuilder, ConversationMemory
from src.workflow import AdaptiveRAGNodes, initial_state, compile_graph


class FakeRetriever:
    def __init__(self,docs): self.documents=docs; self.queries=[]
    def invoke(self,q): self.queries.append(q); return self.documents

class FakeModel:
    def __init__(self,replies): self.replies=iter(replies)
    def json(self,prompt,payload): return next(self.replies)
    def text(self,prompt,payload): return 'Hello!'

GOOD={'grounded':True,'relevant':True,'citations_supported':True,'unsupported_claims':[],'feedback':'OK'}
BAD={'grounded':False,'relevant':True,'citations_supported':False,'unsupported_claims':['wrong fact'],'feedback':'Correct using passage 1'}
ROUTE={'route':'documents','question':'How many attention heads?'}
GRADE={'relevant_ids':[1],'sufficient':True}
CLAIMS={'claims':[{'text':'The model has eight heads.','ids':[1]}]}
DOC=Document('The model has eight attention heads.',{'title':'paper','page_number':5,'chunk_id':'x'})

class LocalRunner:
    """Test harness for the exact node methods without requiring LangGraph installed."""
    def __init__(self,nodes): self.n=nodes
    def invoke(self,s,config=None):
        n=self.n
        s.update(n.route_question(s))
        if s['route']=='direct': s.update(n.direct_answer(s)); return s
        while True:
            s.update(n.retrieve_documents(s)); s.update(n.grade_documents(s))
            decision=n.decide_after_grading(s)
            if decision=='fallback': s.update(n.fallback(s)); return s
            if decision=='generate': break
            s.update(n.rewrite_query(s))
        while True:
            s.update(n.generate_answer(s)); s.update(n.verify_answer(s))
            decision=n.decide_after_verification(s)
            if decision=='finalize': s.update(n.finalize_answer(s)); return s
            if decision=='reject': s.update(n.fallback(s)); return s

class CitationTests(unittest.TestCase):
    def test_unicode_and_grouped(self):
        self.assertEqual(normalize_citations('A【1】 B［２］ C [ 3, 1 ] D【2、3】'), 'A[1] B[2] C [3] [1] D[2] [3]')
        self.assertEqual(extract_citations('A【3】 B［１］ [3, 2]'),[3,1,2])
    def test_preserve_numbers(self):
        self.assertFalse(validate_citations('【9】',3)[0]); self.assertFalse(validate_citations('[0]',3)[0]); self.assertFalse(validate_citations('none',3)[0])
    def test_mapping(self):
        docs=[DOC,Document('other',{'page_number':2})]
        rows=evidence_records('【2】 [1] [2]',docs)
        self.assertEqual([r['citation_id'] for r in rows],[2,1]); self.assertEqual(rows[1]['page_number'],5)
    def test_normalization_idempotent(self):
        s=normalize_citations('【1, 2】'); self.assertEqual(s,normalize_citations(s))

class IngestionTests(unittest.TestCase):
    def test_chunk_bounds_and_metadata(self):
        d=Document('Paragraph about attention. '*90,{'source':'test','page_number':2})
        c=chunk_documents([d],size=300,overlap=50)
        self.assertGreater(len(c),1); self.assertTrue(all(0<len(x.page_content)<=300 for x in c)); self.assertTrue(all(x.metadata['page_number']==2 for x in c))
        self.assertEqual(len({x.metadata['chunk_id'] for x in c}),len(c))
    def test_original_pdf(self):
        docs,notes=load_bytes('attention.pdf',(ROOT/'data'/'attention.pdf').read_bytes())
        self.assertGreater(len(docs),50); self.assertTrue(any('attention' in x.page_content.lower() for x in docs))
        self.assertTrue(all(1<=x.metadata['page_number']<=15 for x in docs))
    def test_text_upload_and_traversal(self):
        docs,_=load_bytes('../../x.txt',b'one example'); self.assertEqual(docs[0].metadata['source'],'x.txt')
        with self.assertRaises(AppError): load_bytes('bad.exe',b'abc')
        with self.assertRaises(AppError): load_bytes('bad.pdf',b'abc')
        with self.assertRaises(AppError): load_bytes('x.png',b'abc')
    def test_urls(self):
        self.assertTrue(safe_url('https://en.wikipedia.org/wiki/Test')); self.assertFalse(safe_url('javascript:alert(1)')); self.assertFalse(safe_url('https://user:pass@example.com'))
    def test_base_offline(self):
        with patch.dict('os.environ',{'RAG_LOAD_WEB':'false'}):
            docs,warnings=load_base(); self.assertGreater(len(docs),50); self.assertFalse(any(x.metadata['source']=='url.txt' for x in docs))

class CacheTests(unittest.TestCase):
    def test_incremental_and_restart(self):
        calls=[]
        def encoder(texts):
            calls.extend(texts); return np.array([[len(t),1,2] for t in texts],dtype=np.float32)
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'index.db'; a=PersistentVectorStore(path,'test')
            first=a.vectors(['a','a','bb'],encoder); self.assertEqual(calls,['a','bb']); self.assertEqual(first.shape,(3,3))
            b=PersistentVectorStore(path,'test'); b.vectors(['bb','a'],encoder); self.assertEqual(len(calls),2)
            b.vectors(['a','ccc'],encoder); self.assertEqual(calls[-1],'ccc'); self.assertEqual(len(calls),3)
    @unittest.skipUnless(importlib.util.find_spec('faiss') and importlib.util.find_spec('rank_bm25'),'FAISS/BM25 not installed')
    def test_real_index(self):
        from src.retrieval import HybridRetriever
        calls=[]
        def enc(texts):
            calls.extend(texts); a=np.zeros((len(texts),384),dtype=np.float32)
            for i,t in enumerate(texts): a[i,0 if 'attention' in t else 1]=1
            return a
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'cache.db'; docs=[DOC,Document('cats dogs',{'chunk_id':'y'})]
            a=HybridRetriever(docs,PersistentVectorStore(p,'test'),encoder=enc,ranker=None)
            self.assertEqual(len(calls),2)
            b=HybridRetriever(docs,PersistentVectorStore(p,'test'),encoder=enc,ranker=None)
            self.assertEqual(len(calls),2)
            self.assertEqual(b.invoke('attention')[0].metadata['chunk_id'],'x')

class WorkflowTests(unittest.TestCase):
    def run_fake(self,replies,external=None,docs=None,allow_external=False):
        r=FakeRetriever([DOC] if docs is None else docs); g=GraphBuilder(r,FakeModel(replies),graph_factory=LocalRunner,external=external)
        return g.run('How many attention heads?',thread_id='x',allow_external=allow_external),r,g
    def test_verified(self):
        out,r,g=self.run_fake([ROUTE,GRADE,CLAIMS,GOOD]); self.assertTrue(out['answer_verified']); self.assertEqual(out['citation_sources'][0]['citation_id'],1); self.assertEqual(out['llm_calls'],4); self.assertNotIn('draft',out)
    def test_self_correction(self):
        wrong={'claims':[{'text':'The model uses 32 heads.','ids':[1]}]}
        out,_,_=self.run_fake([ROUTE,GRADE,wrong,BAD,CLAIMS,GOOD]); self.assertTrue(out['answer_verified']); self.assertEqual(out['answer_attempts'],2); self.assertNotIn('32',out['answer'])
    def test_invalid_ids_fail_closed(self):
        bad={'claims':[{'text':'Eight heads','ids':[9]}]}
        out,_,_=self.run_fake([ROUTE,GRADE,bad,bad]); self.assertFalse(out['answer_verified']); self.assertEqual(out['citation_sources'],[]); self.assertEqual(out['answer_attempts'],2)
    def test_malformed_verifier(self):
        out,_,_=self.run_fake([ROUTE,GRADE,CLAIMS,{},CLAIMS,{'grounded':'true','relevant':True,'citations_supported':True,'unsupported_claims':[],'feedback':'x'}]); self.assertFalse(out['answer_verified'])
    def test_retrieval_retry(self):
        out,r,_=self.run_fake([ROUTE,{'relevant_ids':[],'sufficient':False},{'query':'eight attention heads'},GRADE,CLAIMS,GOOD]); self.assertEqual(out['attempts'],2); self.assertEqual(r.queries[-1],'eight attention heads'); self.assertTrue(out['answer_verified'])
    def test_no_evidence(self):
        out,r,_=self.run_fake([ROUTE,{'query':'retry'}],docs=[]); self.assertEqual(out['status'],'insufficient_evidence'); self.assertEqual(out['attempts'],2)
    def test_external_is_opt_in(self):
        def tool(*args): raise AssertionError('Must not call external')
        out,r,_=self.run_fake([{'route':'wikipedia','question':'heads'},GRADE,CLAIMS,GOOD],external=tool); self.assertEqual(out['route'],'documents')
    def test_external_verified(self):
        calls=[]
        def tool(name,q): calls.append(name); return [DOC]
        out,r,_=self.run_fake([{'route':'wikipedia','question':'heads'},GRADE,CLAIMS,GOOD],external=tool,allow_external=True); self.assertEqual(calls,['wikipedia']); self.assertEqual(r.queries,[]); self.assertTrue(out['answer_verified'])
    def test_memory_isolation(self):
        m=ConversationMemory()
        for i in range(8): m.remember('a',f'q{i}','answer')
        self.assertEqual(len(m.get('a')),6); self.assertEqual(m.get('b'),[]); m.clear('a'); self.assertEqual(m.get('a'),[])
    def test_followup_integration(self):
        model=FakeModel([ROUTE,GRADE,CLAIMS,GOOD,{'question':'What are the advantages of multi-head attention?','route':'documents'},GRADE,CLAIMS,GOOD]); r=FakeRetriever([DOC]); g=GraphBuilder(r,model,graph_factory=LocalRunner)
        g.run('Explain attention',thread_id='a'); second=g.run('What are its advantages?',thread_id='a')
        self.assertEqual(r.queries[-1],'What are the advantages of multi-head attention?'); self.assertEqual(second['conversation_history'][2]['content'],'What are its advantages?'); self.assertEqual(g.memory.get('b'),[])
    @unittest.skipUnless(importlib.util.find_spec('langgraph'),'LangGraph not installed')
    def test_real_langgraph(self):
        g=GraphBuilder(FakeRetriever([DOC]),FakeModel([ROUTE,GRADE,CLAIMS,GOOD])); out=g.run('heads','thread'); self.assertTrue(out['answer_verified']); self.assertEqual(len(out['conversation_history']),2)

if __name__=='__main__': unittest.main()
