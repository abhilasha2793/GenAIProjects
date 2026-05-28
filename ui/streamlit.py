import streamlit as st
import sys
import os

# =================================================
# ADD PROJECT ROOT TO PATH
# =================================================
sys.path.append(
    os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..")
    )
)

# =================================================
# IMPORT CHAT FUNCTION
# =================================================
from app import generate_response

# =================================================
# PAGE CONFIG
# =================================================
st.set_page_config(
    page_title="RAG Chatbot",
    page_icon="🤖",
    layout="centered"
)

# =================================================
# TITLE
# =================================================
st.title("🚀 RAG Chatbot")

st.write("Ask questions from your PDF documents")

# =================================================
# CHAT HISTORY
# =================================================
if "history" not in st.session_state:
    st.session_state.history = []

# =================================================
# USER INPUT
# =================================================
query = st.text_input("Enter your question")

# =================================================
# SUBMIT BUTTON
# =================================================
if st.button("Submit"):

    if query.strip():

        # Get history
        history = "\n".join(
            st.session_state.history[-4:]
        )

        # Generate response
        response = generate_response(
            query,
            history
        )

        # Save conversation
        st.session_state.history.append(
            f"User: {query}"
        )

        st.session_state.history.append(
            f"Bot: {response}"
        )

        # Show answer
        st.write("## 🤖 Answer")

        st.write(response)

# =================================================
# SHOW LAST 4 CHATS
# =================================================
if st.session_state.history:

    st.write("---")
    st.write("## 🧠 Last 4 Interactions")

    for chat in st.session_state.history[-8:]:
        st.write(chat)