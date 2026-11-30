from qdrant_client import QdrantClient, models

client = QdrantClient(url="http://localhost:6333")

collection_name = "kubernetes_hybrid_v2"

if client.collection_exists(collection_name):
    print(f"Collection '{collection_name}' already exists.")
else:
    client.create_collection(
        collection_name=collection_name,
        vectors_config={
            "dense": models.VectorParams(
                size=768,
                distance=models.Distance.COSINE
            )
        },
        sparse_vectors_config={
            "sparse": models.SparseVectorParams(
                modifier=models.Modifier.IDF
            )
        }
    )

    print("Hybrid collection created successfully!")

print(client.get_collection(collection_name))