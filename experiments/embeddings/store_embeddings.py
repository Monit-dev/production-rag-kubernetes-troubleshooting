import os
from dotenv import load_dotenv
from google import genai
from google.genai import types

from qdrant_client import QdrantClient
from qdrant_client.models import PointStruct

from ingest import load_document, chunk_document


# Load environment variables
load_dotenv()

# Initialize Gemini client
client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY")
)

# Connect to Qdrant
qdrant_client = QdrantClient(
    url="http://localhost:6333"
)

collection_name = "kubernetes_rag_v2"


# Load document
document = load_document(
    "data/raw/kubernetes_troubleshooting.txt"
)

# Split document into chunks
chunk_records = chunk_document(document)


print("Document loaded successfully!")
print("Total chunks:", len(chunk_records))

# Verify Qdrant connection and collection
collection_info = qdrant_client.get_collection(
    collection_name
)

print("Connected to Qdrant successfully!")
print("Collection:", collection_name)
print(
    "Vector dimensions:",
    collection_info.config.params.vectors.size
)

# Generate embeddings for each chunk
embedded_records = []

for record in chunk_records:

    response = client.models.embed_content(
        model="gemini-embedding-001",
        contents=record["text"],
        config=types.EmbedContentConfig(
            task_type="RETRIEVAL_DOCUMENT",
            output_dimensionality=768
        )
    )

    embedding = response.embeddings[0].values

    embedded_record = {
        "text": record["text"],
        "metadata": record["metadata"],
        "embedding": embedding
    }

    embedded_records.append(embedded_record)


print("\nEmbedding generation completed!")
print("Total embedded records:", len(embedded_records))

for record in embedded_records:
    print(
        "Chunk:",
        record["metadata"]["chunk_index"],
        "| Vector dimensions:",
        len(record["embedding"])
    )

# Convert embedded records into Qdrant points
points = []

for record in embedded_records:

    point = PointStruct(
        id=record["metadata"]["chunk_index"],
        vector=record["embedding"],
        payload={
            "text": record["text"],
            **record["metadata"]
        }
    )

    points.append(point)


# Store points in Qdrant
qdrant_client.upsert(
    collection_name=collection_name,
    points=points
)

print("\nSuccessfully stored embeddings in Qdrant!")
print("Total points inserted:", len(points))

# Verify records stored in Qdrant
stored_points, next_page_offset = qdrant_client.scroll(
    collection_name=collection_name,
    limit=10,
    with_payload=True,
    with_vectors=False
)

print("\nVerifying stored records...")
print("Total records retrieved:", len(stored_points))

for point in stored_points:
    print("\nPoint ID:", point.id)
    print("Source:", point.payload["source"])
    print("Chunk index:", point.payload["chunk_index"])
    print("Platform:", point.payload["platform"])
    print("Text:", point.payload["text"][:120])
    print("-" * 50)