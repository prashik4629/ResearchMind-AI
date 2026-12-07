"""Local embeddings, persistent SQLite/FAISS, BM25 and cross-encoder RRF."""
import hashlib
import json
import logging
import re
import sqlite3
import threading
from collections import defaultdict
from contextlib import closing
from functools import lru_cache
from pathlib import Path

import numpy as np
from src.config import ROOT, flag
from src.documents import Document, digest

log = logging.getLogger(__name__)
MODEL = 'sentence-transformers/all-MiniLM-L6-v2'
RERANKER = 'cross-encoder/ms-marco-MiniLM-L6-v2'
MODEL_KEY = MODEL + '|normalized-float32|v2'
MODEL_LOCK = threading.RLock()


def tokenize(text):
    return re.findall(r'\b\w+\b', text.casefold())


@lru_cache(maxsize=1)
def embedding_model():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(MODEL, device='cpu')


@lru_cache(maxsize=1)
def reranking_model():
    from sentence_transformers import CrossEncoder
    return CrossEncoder(RERANKER, device='cpu', max_length=512)


def embed(texts):
    with MODEL_LOCK:
        return embedding_model().encode(texts, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False, batch_size=32)


def rerank(query, docs):
    with MODEL_LOCK:
        return reranking_model().predict([(query, d.page_content) for d in docs], show_progress_bar=False, batch_size=8)


class PersistentVectorStore:
    def __init__(self, path=ROOT / '.rag_cache' / 'index.sqlite3', model_key=MODEL_KEY):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.model_key = model_key
        with closing(self.connect()) as conn, conn:
            conn.execute('CREATE TABLE IF NOT EXISTS vectors(model TEXT, hash TEXT, value BLOB, PRIMARY KEY(model,hash))')
            conn.execute('CREATE TABLE IF NOT EXISTS indexes(model TEXT PRIMARY KEY, fingerprint TEXT, value BLOB, checksum TEXT)')

    def connect(self):
        return sqlite3.connect(self.path, timeout=30)

    def vectors(self, texts, encoder):
        keys = [digest(t) for t in texts]
        found = {}
        with closing(self.connect()) as conn, conn:
            for k in set(keys):
                row = conn.execute('SELECT value FROM vectors WHERE model=? AND hash=?', (self.model_key, k)).fetchone()
                if row:
                    value = np.frombuffer(row[0], dtype=np.float32)
                    if value.size and np.isfinite(value).all():
                        found[k] = value.copy()
            pending = dict((k,t) for k,t in zip(keys,texts) if k not in found)
            if pending:
                fresh = np.asarray(encoder(list(pending.values())), dtype=np.float32)
                if fresh.ndim != 2 or fresh.shape[0] != len(pending) or not np.isfinite(fresh).all():
                    raise ValueError('Invalid embedding matrix')
                for k, v in zip(pending, fresh):
                    found[k] = v
                    conn.execute('INSERT OR REPLACE INTO vectors VALUES(?,?,?)', (self.model_key,k,v.tobytes()))
            log.info('[Cache] Reused %d unique embeddings; new %d', len(set(keys))-len(pending), len(pending))
        return np.ascontiguousarray(np.stack([found[k] for k in keys]), dtype=np.float32)

    def load_index(self, fingerprint, count, dimension):
        import faiss
        with closing(self.connect()) as conn:
            row = conn.execute('SELECT value,checksum FROM indexes WHERE model=? AND fingerprint=?', (self.model_key,fingerprint)).fetchone()
        if row and digest(row[0]) == row[1]:
            try:
                index = faiss.deserialize_index(np.frombuffer(row[0], dtype=np.uint8).copy())
                if isinstance(index, faiss.IndexFlatIP) and index.ntotal == count and index.d == dimension:
                    log.info('[Cache] Existing FAISS index loaded')
                    return index
            except Exception:
                log.warning('FAISS cache invalid; rebuilding')
        return None

    def save_index(self, fingerprint, index):
        import faiss
        blob = faiss.serialize_index(index).tobytes()
        with closing(self.connect()) as conn, conn:
            conn.execute('INSERT OR REPLACE INTO indexes VALUES(?,?,?,?)', (self.model_key,fingerprint,blob,digest(blob)))


class HybridRetriever:
    def __init__(self, documents, cache=None, encoder=embed, ranker=rerank, top_k=6, base=None):
        import faiss
        from rank_bm25 import BM25Okapi
        self.documents = [d for d in documents if tokenize(d.page_content)]
        self.encoder, self.ranker, self.top_k = encoder, ranker, top_k
        self.index = self.bm25 = None
        self.matrix = None
        self.tokens = [tokenize(d.page_content) for d in self.documents]
        if not self.documents:
            return
        texts = [d.page_content for d in self.documents]
        fingerprint = digest(json.dumps([digest(t) for t in texts]))
        if cache is not None:
            # Known model dimension; full index reload avoids document embedding calls.
            self.index = cache.load_index(fingerprint, len(texts), 384)
        if self.index is not None:
            self.matrix = self.index.reconstruct_n(0, len(texts))
        else:
            if base is not None and base.matrix is not None:
                previous = {digest(d.page_content): v for d,v in zip(base.documents,base.matrix)}
                missing = {digest(t):t for t in texts if digest(t) not in previous}
                if missing:
                    previous.update(zip(missing, encoder(list(missing.values()))))
                self.matrix = np.asarray([previous[digest(t)] for t in texts],dtype=np.float32)
            else:
                self.matrix = cache.vectors(texts, encoder) if cache is not None else np.asarray(encoder(texts),dtype=np.float32)
            self.matrix = np.ascontiguousarray(self.matrix, dtype=np.float32)
            if self.matrix.ndim != 2 or self.matrix.shape[0] != len(texts) or not np.isfinite(self.matrix).all():
                raise ValueError('Invalid embeddings')
            faiss.normalize_L2(self.matrix)
            self.index = faiss.IndexFlatIP(self.matrix.shape[1])
            self.index.add(self.matrix)
            if cache is not None:
                cache.save_index(fingerprint,self.index)
        self.bm25 = BM25Okapi(self.tokens)
        log.info('[Index] %d chunks ready',len(self.documents))

    def invoke(self, query):
        import faiss
        if self.index is None or not query.strip():
            return []
        q = np.ascontiguousarray(self.encoder([query]),dtype=np.float32)
        faiss.normalize_L2(q)
        _, indices = self.index.search(q, min(12,len(self.documents)))
        dense = [int(i) for i in indices[0] if i >= 0]
        tokens = tokenize(query)
        kw_scores = self.bm25.get_scores(tokens)
        kw = sorted((i for i, t in enumerate(self.tokens) if set(tokens).intersection(t)), key=lambda i: (-kw_scores[i],i))[:12]
        scores = defaultdict(float)
        for ranking in (dense,kw):
            for rank, i in enumerate(ranking,1):
                scores[i] += 1/(60+rank)
        ids = sorted(scores,key=lambda i: (-scores[i],i))[:16]
        ranked = [(i,None) for i in ids]
        if self.ranker is not None and ids:
            try:
                values = self.ranker(query,[self.documents[i] for i in ids])
                if len(values) != len(ids) or not np.isfinite(values).all():
                    raise ValueError('Invalid reranker output')
                ranked = sorted(zip(ids,map(float,values)),key=lambda item: -item[1])
            except Exception as exc:
                log.warning('Reranker unavailable (%s); using RRF',type(exc).__name__)
        out = []
        for i, score in ranked[:self.top_k]:
            doc = self.documents[i]
            out.append(Document(doc.page_content,dict(doc.metadata,rrf_score=scores[i],rerank_score=score)))
        return out


@lru_cache(maxsize=1)
def base_retriever():
    from src.documents import load_base
    documents, warnings = load_base()
    return HybridRetriever(documents, cache=PersistentVectorStore(), ranker=rerank if flag('RAG_ENABLE_RERANK') else None), warnings
