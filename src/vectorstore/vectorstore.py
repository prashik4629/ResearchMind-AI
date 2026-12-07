from src.retrieval import HybridRetriever, PersistentVectorStore, embed, rerank

class VectorStore:
    def __init__(self, enable_reranking=True, top_k=6):
        self.ranker = rerank if enable_reranking else None
        self.top_k = top_k
        self.retriever = None
    def create_vectorstore(self, documents):
        self.retriever = HybridRetriever(documents, cache=PersistentVectorStore(), ranker=self.ranker, top_k=self.top_k)
        return self.retriever.index
    def get_retriever(self):
        if self.retriever is None:
            raise ValueError('Initialize the vector store first.')
        return self.retriever
