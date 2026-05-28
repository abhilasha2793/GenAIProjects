"""
=========================================================
📌 RAG APPLICATION (FINAL COMPLETE VERSION)
=========================================================

FEATURES:
✅ Chroma Vector Database
✅ HuggingFace Embeddings
✅ FLAN-T5 Model
✅ LCEL RAG Pipeline
✅ Hallucination Reduction
✅ Chat History (Last 4 Chats)
✅ Clean PDF Context
✅ Streamlit Ready
✅ Production Style Structure

=========================================================
"""

# =================================================
# 🔧 ENVIRONMENT CONFIG
# =================================================
import os
import re
import logging

os.environ["ANONYMIZED_TELEMETRY"] = "False"
os.environ["CHROMA_TELEMETRY"] = "False"

logging.getLogger("chromadb").setLevel(logging.ERROR)


# =================================================
# 📦 IMPORTS
# =================================================
from transformers import pipeline

from langchain_chroma import Chroma

from langchain_community.embeddings import HuggingFaceEmbeddings

from langchain_community.llms import HuggingFacePipeline

from langchain_core.prompts import ChatPromptTemplate


# =================================================
# 💾 CHAT MEMORY
# =================================================
chat_history = []


# =================================================
# 🧠 LOAD VECTOR DATABASE
# =================================================
def load_vector_db():
    """
    Loads Chroma Vector Database.
    """

    print("\n🧠 Loading Embedding Model...\n")

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    print("🗄️ Loading Chroma DB...\n")

    db = Chroma(
        persist_directory="vector_db",
        embedding_function=embeddings
    )

    return db


db = load_vector_db()


# =================================================
# 🔎 RETRIEVER
# =================================================
retriever = db.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 2}
)


# =================================================
# 🤖 LOAD LLM
# =================================================
def load_llm():
    """
    Loads FLAN-T5 model.
    """

    print("🤖 Loading FLAN-T5...\n")

    pipe = pipeline(
        task="text2text-generation",

        model="google/flan-t5-base",

        max_new_tokens=128,

        do_sample=False,

        clean_up_tokenization_spaces=True
    )

    llm = HuggingFacePipeline(
        pipeline=pipe
    )

    return llm


llm = load_llm()


# =================================================
# 🧹 CLEAN TEXT
# =================================================
def clean_text(text):
    """
    Cleans noisy PDF artifacts.
    """

    # Remove extra spaces/newlines
    text = re.sub(r"\s+", " ", text)

    # Remove OCR noise
    text = re.sub(r"xandyrespectively", "", text)

    # Remove isolated chars
    text = re.sub(r"\b[a-zA-Z]\b", "", text)

    return text.strip()


# =================================================
# 📄 FORMAT RETRIEVED DOCS
# =================================================
def format_docs(docs):
    """
    Formats retrieved documents.
    """

    cleaned_docs = []

    for doc in docs:

        cleaned = clean_text(doc.page_content)

        cleaned_docs.append(cleaned)

    final_text = "\n\n".join(cleaned_docs)

    # Limit context size
    return final_text[:1000]


# =================================================
# 🧩 PROMPT TEMPLATE
# =================================================
prompt = ChatPromptTemplate.from_template("""
You are a helpful AI assistant.

Use ONLY the provided context.

Previous Conversation:
{history}

Rules:
- Explain clearly in beginner-friendly language.
- Do NOT hallucinate.
- Do NOT generate random text.
- Keep answer concise.
- If answer is unavailable, say:
  "I could not find the answer in the documents."

------------------------------------------------

CONTEXT:
{context}

------------------------------------------------

QUESTION:
{input}

ANSWER:
""")


# =================================================
# 🚀 RAG RESPONSE FUNCTION
# =================================================
def generate_response(query, history):
    """
    Generates response using RAG pipeline.
    """

    # ---------------------------------------------
    # Retrieve documents
    # ---------------------------------------------
    docs = retriever.invoke(query)

    # ---------------------------------------------
    # Format context
    # ---------------------------------------------
    context = format_docs(docs)

    # ---------------------------------------------
    # Build prompt
    # ---------------------------------------------
    final_prompt = prompt.format(
        history=history,
        context=context,
        input=query
    )

    # ---------------------------------------------
    # Generate response
    # ---------------------------------------------
    response = llm.invoke(final_prompt)

    return response


# =================================================
# 💬 CHAT LOOP
# =================================================
def chat():
    """
    Interactive chatbot loop.
    """

    print("\n===================================")
    print("🚀 RAG SYSTEM READY")
    print("Type 'exit' to quit")
    print("===================================\n")

    global chat_history

    while True:

        # -----------------------------------------
        # User Input
        # -----------------------------------------
        query = input("You: ").strip()

        # -----------------------------------------
        # Exit
        # -----------------------------------------
        if query.lower() == "exit":

            print("\n👋 Goodbye!\n")
            break

        # -----------------------------------------
        # Empty input
        # -----------------------------------------
        if not query:

            print("⚠️ Please enter a question.\n")
            continue

        try:

            # -----------------------------------------
            # Last 4 chat history
            # -----------------------------------------
            recent_history = "\n".join(
                chat_history[-4:]
            )

            # -----------------------------------------
            # Generate response
            # -----------------------------------------
            response = generate_response(
                query,
                recent_history
            )

            # -----------------------------------------
            # Print response
            # -----------------------------------------
            print("\nBot:", response, "\n")

            # -----------------------------------------
            # Save chat history
            # -----------------------------------------
            chat_history.append(
                f"User: {query}"
            )

            chat_history.append(
                f"Bot: {response}"
            )

        except Exception as e:

            print("\n❌ ERROR:", str(e), "\n")


# =================================================
# 🚀 MAIN
# =================================================
if __name__ == "__main__":

    chat()