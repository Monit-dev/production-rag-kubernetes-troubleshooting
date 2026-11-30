from sentence_transformers import CrossEncoder
from qdrant_client import QdrantClient

# Initialize CrossEncoder
print("Loading CrossEncoder model...")

reranker = CrossEncoder(
    "cross-encoder/ms-marco-MiniLM-L6-v2",
    device="cpu"
)

print("CrossEncoder loaded successfully!")

# Connect to Qdrant
qdrant_client = QdrantClient(
    url="http://localhost:6333"
)

collection_name = "kubernetes_hybrid_v2"

# Retrieve all documents
response = qdrant_client.scroll(
    collection_name=collection_name,
    limit=100,
    with_payload=True,
    with_vectors=False
)

documents = response[0]

print("\nDocuments retrieved:", len(documents))

for doc in documents:
    print("\nTopic:", doc.payload["topic"])

# Test queries
test_queries = [
    "Why does my Kubernetes pod keep restarting?",
    "Which Kubernetes commands can help investigate a pod in CrashLoopBackOff?",
    "How do I fix a memory leak causing my Kubernetes container to restart?"
]

print("\nTest queries prepared:", len(test_queries))

# Run CrossEncoder against all documents
for query in test_queries:

    print("\n" + "=" * 60)
    print("QUERY:", query)
    print("=" * 60)

    # Prepare query-document pairs
    pairs = [
        (query, doc.payload["text"])
        for doc in documents
    ]

    # Calculate relevance scores
    scores = reranker.predict(pairs)

    # Combine documents and scores
    ranked_results = sorted(
        zip(documents, scores),
        key=lambda item: float(item[1]),
        reverse=True
    )

    # Display rankings
    for rank, (doc, score) in enumerate(
        ranked_results,
        start=1
    ):
        print(
            f"Rank {rank}: "
            f"{doc.payload['topic']} "
            f"(Score: {float(score):.4f})"
        )

print("\n========== DOCUMENT CONTENTS ==========")

for doc in documents:
    print("\n" + "=" * 60)
    print("TOPIC:", doc.payload["topic"])
    print("=" * 60)
    print(doc.payload["text"])