# backend/config.py
import os
from dotenv import load_dotenv

load_dotenv()

CHROMA_DB_PATH = os.getenv("CHROMA_DB_PATH", "./embeddings/chroma")
GEMINI_API_KEY    = os.getenv("GEMINI_API_KEY")