"""
=================================================
📌 RAG EVALUATION
=================================================
"""

import os
import sys

sys.path.append(
    os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..")
    )
)

from app import generate_response

# =================================================
# 📁 CREATE REPORTS FOLDER
# =================================================
# =================================================
# 📁 SAVE PATH
# =================================================
REPORT_FOLDER = os.path.dirname(__file__)

RESULT_FILE = os.path.join(
    REPORT_FOLDER,
    "rag_evaluation_report.txt"
)

print("Saving at:")
print(RESULT_FILE)


# =================================================
# QUESTIONS
# =================================================
questions = [

    "What is self attention?",

    "What is transformer architecture?",

    "What are embeddings?",

    "What is semantic retrieval?",

    "What is hallucination?",

    "What is multi-head attention?",

    "What is positional encoding?",

    "Why are transformers important?",

    "What is vector database?",

    "What is RAG?"
]


# =================================================
# EVALUATION
# =================================================
scores = []

results = []

for i, q in enumerate(questions, start=1):

    answer = generate_response(q, "")

    print("\nQUESTION:", q)

    print("ANSWER:", answer)

    # -----------------------------------------
    # SIMPLE SCORING
    # -----------------------------------------
    if len(answer) > 20:

        score = 1

    else:

        score = 0

    scores.append(score)

    # Save result
    results.append(
        f"""
QUESTION {i}:
{q}

ANSWER:
{answer}

SCORE:
{score}

==================================================
"""
    )


# =================================================
# FINAL SCORE
# =================================================
accuracy = sum(scores) / len(scores)

final_result = f"""

==================================================
FINAL EVALUATION SCORE: {accuracy}
==================================================
"""

print(final_result)

results.append(final_result)


# =================================================
# SAVE FILE
# =================================================
with open(RESULT_FILE, "w") as f:

    f.write("\n".join(results))

print(f"\n✅ Evaluation saved at: {RESULT_FILE}")