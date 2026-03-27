import pandas as pd
import re
import torch

from sentence_transformers import SentenceTransformer, util
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

# -------------------------------
# Load Dataset
# -------------------------------
data = pd.read_excel("data.xlsx")
data.columns = ["question", "answer"]

# -------------------------------
# Clean Text
# -------------------------------
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'\n', ' ', text)
    text = re.sub(r'[^a-zA-Z0-9 ]', '', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

data["question"] = data["question"].apply(clean_text)
data["answer"] = data["answer"].apply(clean_text)

# -------------------------------
# Split Multiple Questions
# -------------------------------
def split_questions(query):
    return re.split(r'\?| and ', query)

# -------------------------------
# Models
# -------------------------------
embed_model = SentenceTransformer("all-MiniLM-L6-v2")
question_embeddings = embed_model.encode(data["question"].tolist())

model_name = "google/flan-t5-base"
tokenizer = AutoTokenizer.from_pretrained(model_name)
llm_model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

# -------------------------------
# MAIN FUNCTION
# -------------------------------
def agent_answer(query):

    queries = split_questions(query)
    all_answers = []
    routes = []

    for q in queries:
        q = clean_text(q)
        if not q:
            continue

        query_embedding = embed_model.encode(q)
        scores = util.cos_sim(query_embedding, question_embeddings)[0]

        best_match = scores.argmax().item()
        best_score = scores[best_match].item()

        # -------------------------------
        # DATASET RESPONSE
        # -------------------------------
        if best_score >= 0.60:
            route = "DATASET"
            final_answer = data["answer"][best_match]

        # -------------------------------
        # LLM RESPONSE
        # -------------------------------
        else:
            domain_keywords = [
                "salesforce", "workflow", "case", "object",
                "trigger", "apex", "validation", "crm"
            ]

            if any(word in q for word in domain_keywords):
                route = "DOMAIN_LLM"
            else:
                route = "GENERAL_LLM"

            # Build context (top 3)
            top_results = torch.topk(scores, k=3)
            context = ""

            for score, idx in zip(top_results.values, top_results.indices):
                context += f"Q: {data['question'][idx.item()]}\n"
                context += f"A: {data['answer'][idx.item()]}\n\n"

            prompt = f"""
You are a helpful assistant.

Context:
{context}

Question: {q}

Give a clear and correct answer:
"""

            inputs = tokenizer(prompt, return_tensors="pt")

            outputs = llm_model.generate(
                **inputs,
                max_new_tokens=150
            )

            final_answer = tokenizer.decode(outputs[0], skip_special_tokens=True)

        all_answers.append(final_answer)
        routes.append(route)

    # -------------------------------
    # FINAL OUTPUT
    # -------------------------------
    return routes, " ".join(all_answers)


# -------------------------------
# # TEST LOOP
# # -------------------------------
# if __name__ == "__main__":
#     while True:
#         user_input = input("Ask: ")
#         if user_input.lower() == "exit":
#             break

#         route, answer = agent_answer(user_input)
#         print("Route:", route)
#         print("Answer:", answer)
#         print("-" * 50)