from qdrant_client import QdrantClient

# Connect to Qdrant
client = QdrantClient(url="http://localhost:6333")

# Retrieve existing points
points, next_page_offset = client.scroll(
    collection_name="kubernetes_troubleshooting",
    limit=10,
    with_payload=True,
    with_vectors=True
)

print("Persistence verification:")

for point in points:
    print("ID:", point.id)
    print("Vector:", point.vector)
    print("Payload:", point.payload)