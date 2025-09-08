# backend/vector_store.py
import torch
from sentence_transformers import SentenceTransformer
from langchain_community.vectorstores import Chroma
from langchain.embeddings.base import Embeddings
from typing import List

from config import CHROMA_DB_PATH

# SentenceTransformer 기반 한국어 임베딩 래퍼
class KureEmbeddings(Embeddings):
    def __init__(self, model_name="nlpai-lab/KURE-v1", device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = SentenceTransformer(model_name_or_path=model_name)
        self.model.to(self.device)

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return self.model.encode(texts, show_progress_bar=False, convert_to_numpy=True).tolist()

    def embed_query(self, text: str) -> List[float]:
        return self.model.encode(text, convert_to_numpy=True).tolist()


def get_embedding_model():
    return KureEmbeddings()


def get_vectorstore():
    embedding_model = get_embedding_model()
    return Chroma(
        persist_directory=CHROMA_DB_PATH,
        embedding_function=embedding_model
    )
