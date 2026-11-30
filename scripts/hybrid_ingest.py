import os

from dotenv import load_dotenv
from google import genai
from google.genai import types

from fastembed import SparseTextEmbedding

from qdrant_client import QdrantClient, models
from qdrant_client.models import PointStruct

from scripts.document_processor import load_document, chunk_document


# Load environment variables
load_dotenv()

# Initialize Gemini
gemini_client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY")
)

# Initialize Qdrant
qdrant_client = QdrantClient(
    url="http://localhost:6333"
)

# Initialize BM25 sparse model
sparse_model = SparseTextEmbedding(
    model_name="Qdrant/bm25"
)

# Target collection
collection_name = "kubernetes_hybrid_v2"

print("Gemini client initialized")
print("Qdrant client initialized")
print("BM25 sparse model initialized")

# Load the document
document = load_document(
    "data/raw/kubernetes_troubleshooting.txt"
)

# Split document into chunks
chunk_records = chunk_document(document)

print("\nDocument loaded successfully!")
print("Total chunks:", len(chunk_records))

for record in chunk_records:
    print("\nChunk:", record["metadata"]["chunk_index"])
    print("Topic:", record["metadata"]["topic"])
    print("Text:", record["text"][:100])

# Generate dense and sparse embeddings
embedded_records = []

for record in chunk_records:

    # Generate dense embedding using Gemini
    response = gemini_client.models.embed_content(
        model="gemini-embedding-001",
        contents=record["text"],
        config=types.EmbedContentConfig(
            task_type="RETRIEVAL_DOCUMENT",
            output_dimensionality=768
        )
    )

    dense_vector = response.embeddings[0].values

    # Generate sparse embedding using BM25
    sparse_vector = list(
        sparse_model.embed([record["text"]])
    )[0]

    # Combine everything
    embedded_record = {
        "text": record["text"],
        "metadata": record["metadata"],
        "dense": dense_vector,
        "sparse": {
            "indices": sparse_vector.indices.tolist(),
            "values": sparse_vector.values.tolist()
        }
    }

    embedded_records.append(embedded_record)

print("\nHybrid embedding generation completed!")
print("Total embedded records:", len(embedded_records))

for record in embedded_records:
    print("\nChunk:", record["metadata"]["chunk_index"])
    print("Dense dimensions:", len(record["dense"]))
    print("Sparse non-zero values:", len(record["sparse"]["indices"]))

# Convert embedded records into Qdrant points
points = []

for record in embedded_records:

    point = PointStruct(
        id=record["metadata"]["chunk_index"],

        vector={
            "dense": record["dense"],

            "sparse": models.SparseVector(
                indices=record["sparse"]["indices"],
                values=record["sparse"]["values"]
            )
        },

        payload={
            "text": record["text"],
            **record["metadata"]
        }
    )

    points.append(point)

print("\nQdrant points prepared:", len(points))

# Store hybrid points in Qdrant
qdrant_client.upsert(
    collection_name=collection_name,
    points=points
)

print("\nSuccessfully stored hybrid vectors in Qdrant!")
print("Total points inserted:", len(points))