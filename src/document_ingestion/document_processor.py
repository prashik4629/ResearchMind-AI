from src.documents import load_base, load_bytes, chunk_documents, Document
from src.config import ROOT, Config

class DocumentProcessor:
    DATA_DIR = ROOT / 'data'
    def __init__(self, chunk_size=Config.CHUNK_SIZE, chunk_overlap=Config.CHUNK_OVERLAP):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
    def load_default_corpus(self, urls=None):
        return load_base(urls)
    def split_documents(self, documents):
        return chunk_documents(documents, self.chunk_size, self.chunk_overlap)
