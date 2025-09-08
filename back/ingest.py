import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import Chroma
from langchain.text_splitter import RecursiveCharacterTextSplitter
from vector_store import get_embedding_model
from config import CHROMA_DB_PATH


def load_pdf(file_path: str):
    print(f"[INFO] Loading PDF: {file_path}")
    loader = PyPDFLoader(file_path)
    return loader.load()

def split_documents(documents, chunk_size=1000, chunk_overlap=200):
    print("[INFO] Splitting documents into chunks...")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )
    return splitter.split_documents(documents)

def store_embeddings(docs, persist_directory=CHROMA_DB_PATH):
    print("[INFO] Generating embeddings and storing to Chroma...")
    embeddings = get_embedding_model()
    vectorstore = Chroma.from_documents(
        documents=docs,
        embedding=embeddings,
        persist_directory=persist_directory
    )
    vectorstore.persist()
    print(f"[INFO] ✅ Chroma DB saved to: {persist_directory}")

if __name__ == "__main__":
    pdf_path = os.path.join("..","data", "개인정보보호법.pdf")
    raw_docs = load_pdf(pdf_path)
    docs = split_documents(raw_docs)
    store_embeddings(docs)