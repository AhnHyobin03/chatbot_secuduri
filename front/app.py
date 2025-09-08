import streamlit as st
import requests

st.set_page_config(page_title="보안 FAQ 챗봇", page_icon="🤖")
st.title("🔐 보안 FAQ 챗봇")
st.markdown("보안 관련 질문을 입력해보세요. 챗봇이 도와드릴게요!")

# initialize session state
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []  # list of tuples (speaker, text)
    st.session_state.first_turn = True

question = st.text_input("질문을 입력하세요", key="input_question")

if st.button("질문하기") and question.strip():
    with st.spinner("답변 생성 중..."):
        try:
            # build history payload
            history_payload = []
            for speaker, text in st.session_state.chat_history:
                role = "user" if speaker.startswith("🧑‍💻") else "assistant"
                history_payload.append({"role": role, "content": text})

            payload = {
                "question": question,
                "reset": st.session_state.first_turn,
                "history": history_payload
            }
            res = requests.post("http://localhost:8000/api/chat", json=payload)
            res.raise_for_status()
            data = res.json()
            answer = data.get("answer")

            # append to history
            st.session_state.chat_history.append(("🧑‍💻 나", question))
            st.session_state.chat_history.append(("🤖 챗봇", answer))
            st.session_state.first_turn = False

        except Exception as e:
            st.error(f"오류 발생: {e}")

# 대화 출력 - 최신 질문이 위에 보이도록
st.markdown("## 💬 대화 내용")
for speaker, text in reversed(st.session_state.chat_history):  # 역순 출력
    with st.container():
        if speaker.startswith("🧑‍💻"):
            st.markdown(
                f"<div style='background-color:#e3f2fd; padding:10px; border-radius:10px; margin-bottom:5px;'>"
                f"<b>{speaker}:</b><br>{text}</div>",
                unsafe_allow_html=True
            )
        else:
            st.markdown(
                f"<div style='background-color:#f1f8e9; padding:10px; border-radius:10px; margin-bottom:5px;'>"
                f"<b>{speaker}:</b><br>{text}</div>",
                unsafe_allow_html=True
            )

