
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct

# Connect to the local Qdrant server
client = QdrantClient(url="http://localhost:6333")

# Check whether the connection is working
collections = client.get_collections()

print("Successfully connected to Qdrant!")
print("Available collections:", collections)

# Create the collection only if it does not already exist
if not client.collection_exists("kubernetes_troubleshooting"):
    client.create_collection(
        collection_name="kubernetes_troubleshooting",
        vectors_config=VectorParams(
            size=3,
            distance=Distance.COSINE
        )
    )
    print("Kubernetes troubleshooting collection created!")
else:
    print("Kubernetes troubleshooting collection already exists.")

# Insert a Kubernetes troubleshooting record
client.upsert(
    collection_name="kubernetes_troubleshooting",
    points=[
        PointStruct(
            id=1,
            vector=[0.12, 0.85, 0.34],
            payload={
                "text": "CrashLoopBackOff occurs when a Kubernetes container repeatedly starts and crashes.",
                "platform": "AKS",
                "topic": "Kubernetes",
                "error": "CrashLoopBackOff",
                "source": "kubernetes-troubleshooting-guide"
            }
        )
    ]
)

print("Kubernetes troubleshooting record inserted!")

# Retrieve stored points from Qdrant
points, next_page_offset = client.scroll(
    collection_name="kubernetes_troubleshooting",
    limit=10,
    with_payload=True,
    with_vectors=True
)

print("\nStored records:")

for point in points:
    print("ID:", point.id)
    print("Vector:", point.vector)
    print("Payload:", point.payload)

# Perform similarity search
search_result = client.query_points(
    collection_name="kubernetes_troubleshooting",
    query=[0.12, 0.85, 0.34],
    limit=3,
    with_payload=True
)

print("\nSimilarity search results:")

for point in search_result.points:
    print("ID:", point.id)
    print("Score:", point.score)
    print("Payload:", point.payload)