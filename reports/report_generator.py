"""
=========================================================
📌 REPORT GENERATOR FOR RAG SYSTEM
=========================================================

FEATURES:
✅ Generate PDF report
✅ Save Question + Answer
✅ Professional formatting
✅ Uses ReportLab

OUTPUT:
reports/rag_report.pdf

=========================================================
"""

# =================================================
# 📦 IMPORTS
# =================================================
import sys
import os

sys.path.append(
    os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..")
    )
)

from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer
)

from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.pagesizes import letter

from app import rag_chain


# =================================================
# 📁 CREATE REPORT FOLDER
# =================================================
REPORT_FOLDER = "reports"

os.makedirs(REPORT_FOLDER, exist_ok=True)

REPORT_PATH = os.path.join(
    REPORT_FOLDER,
    "rag_report.pdf"
)


# =================================================
# 📝 GENERATE REPORT
# =================================================
def generate_report(questions):
    """
    Generates PDF report from user questions.
    """

    # Create PDF document
    doc = SimpleDocTemplate(
        REPORT_PATH,
        pagesize=letter
    )

    styles = getSampleStyleSheet()

    content = []

    # =================================================
    # TITLE
    # =================================================
    title = Paragraph(
        "<b>RAG SYSTEM REPORT</b>",
        styles["Title"]
    )

    content.append(title)
    content.append(Spacer(1, 20))

    # =================================================
    # PROCESS QUESTIONS
    # =================================================
    for i, question in enumerate(questions, start=1):

        print(f"Processing Question {i}...")

        try:

             # Run RAG pipeline
             response = rag_chain.invoke(question)

            # Convert response safely to string
             answer = str(response)

        except Exception as e:

            answer = f"ERROR: {str(e)}"

        # ---------------------------------------------
        # Question
        # ---------------------------------------------
        q = Paragraph(
            f"<b>Q{i}:</b> {question}",
            styles["Heading3"]
        )

        # ---------------------------------------------
        # Answer
        # ---------------------------------------------
        a = Paragraph(
            f"<b>Answer:</b> {answer}",
            styles["BodyText"]
        )

        # Add to PDF
        content.append(q)
        content.append(Spacer(1, 10))

        content.append(a)
        content.append(Spacer(1, 20))

    # =================================================
    # BUILD PDF
    # =================================================
    doc.build(content)

    print("\n✅ REPORT GENERATED SUCCESSFULLY")
    print(f"📄 Saved at: {REPORT_PATH}")


# =================================================
# 🚀 MAIN
# =================================================
if __name__ == "__main__":

    sample_questions = [

    "What is self attention?",

    "What is transformer architecture?",

    "What are embeddings?",

    "What is retrieval augmented generation?",

    "What is encoder in transformer?",

    "What is decoder in transformer?",

    "What are attention masks?",

    "What is positional encoding?",

    "Why are transformers better than RNNs?",

    "What is multi-head attention?"
    ]

    generate_report(sample_questions)