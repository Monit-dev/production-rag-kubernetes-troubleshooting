import json
from qdrant_client import QdrantClient

client = QdrantClient(url="http://localhost:6333")

results, _ = client.scroll(
    collection_name="kubernetes_rag_v2",
    limit=100,
    with_payload=True,
    with_vectors=False
)

documents = []

for point in results:
    documents.append({
        "id": point.id,
        "topic": point.payload["topic"],
        "text": point.payload["text"]
    })

with open("reranker_data.json", "w", encoding="utf-8") as file:
    json.dump(documents, file, indent=4, ensure_ascii=False)

print(f"Exported {len(documents)} documents successfully!")

for document in documents:
    print(document["topic"])