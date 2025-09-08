from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from models import ChatRequest, ChatResponse
from chat import ask_question_with_docs

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.post("/api/chat", response_model=ChatResponse)
def chat_api(request: ChatRequest):
    print(f"[INFO] 질문 수신: {request.question}, reset={request.reset}")
    result = ask_question_with_docs(
        request.question,
        history=request.history,
        reset=request.reset
    )
    return ChatResponse(
        answer=result["answer"],
        source=result["source"]
    )

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)