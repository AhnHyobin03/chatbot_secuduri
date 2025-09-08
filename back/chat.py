import os
import requests
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from dotenv import load_dotenv
from typing import List, Dict

from langchain.prompts import PromptTemplate
from langchain_core.runnables import RunnableLambda
from langchain.schema import Document

from vector_store import get_vectorstore, get_embedding_model

# Load environment keys
load_dotenv()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/gemini-1.5-flash:generateContent"
LOG_PATH = "logs/chat_log.txt"
os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)

# --- Web Search configuration ---
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
SEARCH_ENGINE_ID = os.getenv("SEARCH_ENGINE_ID")
WEB_SEARCH_RESULT_COUNT = int(os.getenv("WEB_SEARCH_RESULT_COUNT", 3))

# Prompt template remains unchanged
PROMPT_TEMPLATE = PromptTemplate(
    template="""
당신은 한국의 개인정보보호법에 대해 전문적으로 대답하는 보안 챗봇입니다.
다음은 이전 대화 내용입니다:
{history}

[문서 요약]
{context}

[새로운 질문]
{question}

[답변]
""",
    input_variables=["history", "context", "question"]
)


def gemini_generate(prompt: str) -> str:
    headers = {"Content-Type": "application/json"}
    params = {"key": GEMINI_API_KEY}
    payload = {"contents": [{"parts": [{"text": prompt}]}]}
    response = requests.post(GEMINI_URL, headers=headers, params=params, json=payload)
    response.raise_for_status()
    try:
        return response.json()["candidates"][0]["content"]["parts"][0]["text"]
    except (KeyError, IndexError):
        return "[오류] Gemini 응답 파싱 실패"


def web_search(query: str, num: int = WEB_SEARCH_RESULT_COUNT) -> List[Document]:
    """
    Google Custom Search API를 이용해 실시간 웹 검색 결과를 가져옵니다.
    """
    if not (GOOGLE_API_KEY and SEARCH_ENGINE_ID):
        return []
    url = "https://www.googleapis.com/customsearch/v1"
    params = {
        "key": GOOGLE_API_KEY,
        "cx": SEARCH_ENGINE_ID,
        "q": query,
        "num": num,
    }
    resp = requests.get(url, params=params)
    resp.raise_for_status()
    items = resp.json().get("items", [])
    docs: List[Document] = []
    for item in items:
        snippet = item.get("snippet", "")
        link = item.get("link", "")
        docs.append(Document(page_content=snippet, metadata={"source": link}))
    return docs


def log_conversation_to_file(question: str, answer: str, docs_info: list = None, response_type: str = None):
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write("🟡 질문: " + question.strip() + "\n")
        f.write("🟢 응답: " + answer.strip() + "\n")
        if response_type:
            f.write(f"📌 응답 유형: {response_type}\n")
        if docs_info:
            if len(docs_info) == 1 and docs_info[0]["source"] == "문서 없음 - 일반 지식 기반":
                f.write("📄 문서 정보: 문서 없음 - 일반 지식 기반\n")
            else:
                f.write("📄 문서 및 유사도/웹 정보:\n")
                for i, d in enumerate(docs_info):
                    sim = d.get("similarity")
                    if sim is None:
                        f.write(f"  {i+1}. 웹 출처: {d['source']}\n")
                    else:
                        f.write(f"  {i+1}. 출처: {d['source']} / 유사도: {sim:.4f}\n")
        f.write("-" * 60 + "\n")


def ask_question_with_docs(
    question: str,
    history: List[Dict[str, str]] = None,
    reset: bool = False
) -> dict:
    try:
        # Prepare multi-turn history text
        if reset or not history:
            history_text = ""
        else:
            history_text = "\n".join([
                ("사용자: " + item['content']) if item['role'] == 'user' else ("챗봇: " + item['content'])
                for item in history
            ])

        # 1) Vector store & embedding
        vectorstore = get_vectorstore()
        embedding_model = get_embedding_model()

        # 2) Similarity search (RAG)
        candidate_docs = vectorstore.similarity_search(question, k=10)
        question_vector = np.array(embedding_model.embed_query(question))
        doc_vectors = [embedding_model.embed_query(doc.page_content) for doc in candidate_docs]
        sims = cosine_similarity([question_vector], doc_vectors)[0]

        # 3) Filter by threshold
        SIM_THRESHOLD = 0.6
        filtered_docs = [doc for doc, sim in zip(candidate_docs, sims) if sim >= SIM_THRESHOLD]
        docs_info = [{"source": doc.metadata.get("source", "N/A"), "similarity": float(sim)}
                     for doc, sim in zip(candidate_docs, sims)]

        # 4) Web search 결과 추가
        web_docs = web_search(question)
        for wd in web_docs:
            filtered_docs.append(wd)
            docs_info.append({"source": wd.metadata.get("source", ""), "similarity": None})

        # 5) RAG/웹 혼합 컨텍스트 없을 경우 Fallback
        if not filtered_docs:
            prompt_text = f"{history_text}\n다음 질문에 대해 일반적인 답변을 해주세요:\n{question}"
            chain_fallback = RunnableLambda(lambda x: gemini_generate(x)).with_config(run_name="GeminiFallback")
            answer = chain_fallback.invoke(prompt_text)
            log_conversation_to_file(question, answer, docs_info, response_type="일반 검색")
            return {"answer": answer.strip(), "source": "문서 없음 - 일반 지식 기반"}

        # 6) Build RAG + Web prompt including history
        context = "\n\n".join([doc.page_content for doc in filtered_docs])
        prompt_text = PROMPT_TEMPLATE.format(
            history=history_text,
            context=context,
            question=question
        )
        chain_main = RunnableLambda(lambda x: gemini_generate(x)).with_config(run_name="GeminiRAGChain")
        answer = chain_main.invoke(prompt_text)
        log_conversation_to_file(question, answer, docs_info, response_type="문서+웹 기반")
        return {"answer": answer.strip(), "source": "\n".join([d['source'] for d in docs_info])}

    except Exception as e:
        error_msg = f"[오류] 답변 생성 중 문제 발생: {str(e)}"
        log_conversation_to_file(question, error_msg)
        return {"answer": error_msg, "source": "오류 처리"}


