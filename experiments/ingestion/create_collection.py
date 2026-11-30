
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams

# Connect to local Qdrant
client = QdrantClient(url="http://localhost:6333")

# Define collection name
collection_name = "kubernetes_rag_v2"

# Create collection only if it doesn't exist
if not client.collection_exists(collection_name):

    client.create_collection(
        collection_name=collection_name,
        vectors_config=VectorParams(
            size=768,
            distance=Distance.COSINE
        )
    )

    print("Collection created successfully!")

else:
    print("Collection already exists.")

# Retrieve collection configuration
collection_info = client.get_collection(collection_name)

print("\nCollection details:")
print("Collection:", collection_name)
print("Vector configuration:", collection_info.config.params.vectors)
