import json
from sentence_transformers import CrossEncoder

# Load reranker
reranker = CrossEncoder(
    "cross-encoder/ms-marco-MiniLM-L6-v2",
    device="cpu"
)

# Load actual Qdrant documents
with open("reranker_data.json", "r", encoding="utf-8") as file:
    documents = json.load(file)

evaluation_queries = [
    ("Why does my Kubernetes pod keep restarting?", "CrashLoopBackOff"),
    ("Why can't Kubernetes download my image?", "ImagePullBackOff"),
    ("Why is my pod stuck waiting for a node?", "Pending Pods"),
    ("What causes containers to repeatedly crash?", "CrashLoopBackOff"),
    ("Why is my container image pull failing?", "ImagePullBackOff")
]

correct = 0

for query, expected_topic in evaluation_queries:

    pairs = [(query, doc["text"]) for doc in documents]
    scores = reranker.predict(pairs)

    ranked = sorted(
        zip(documents, scores),
        key=lambda item: item[1],
        reverse=True
    )

    predicted = ranked[0][0]["topic"]
    is_correct = predicted == expected_topic

    correct += int(is_correct)

    print(f"\nQuery: {query}")
    print(f"Expected: {expected_topic}")
    print(f"Predicted: {predicted}")
    print(f"Correct: {is_correct}")

print(f"\nLocal Top-1 Accuracy: {correct}/{len(evaluation_queries)}")