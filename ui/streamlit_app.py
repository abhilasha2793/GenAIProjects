import streamlit as st
import sys
import os

# Add project root to Python path
sys.path.append(
    os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..")
    )
)

from app import rag_chain

# -----------------------------
# Streamlit UI
# -----------------------------
st.set_page_config(page_title="RAG Chatbot")

st.title("🚀 FAANG RAG Chatbot")

query = st.text_input("Ask a question")

if st.button("Submit"):

    if query.strip():

        response = rag_chain.invoke(query)

        st.write("### 🤖 Answer")

        st.write(response)