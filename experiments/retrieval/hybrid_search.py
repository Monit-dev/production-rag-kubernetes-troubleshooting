import os

from dotenv import load_dotenv
from google import genai
from google.genai import types

from fastembed import SparseTextEmbedding

from qdrant_client import QdrantClient, models


# Load environment variables
load_dotenv()

# Initialize Gemini
gemini_client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY")
)

# Initialize BM25
sparse_model = SparseTextEmbedding(
    model_name="Qdrant/bm25"
)

# Initialize Qdrant
qdrant_client = QdrantClient(
    url="http://localhost:6333"
)

collection_name = "kubernetes_hybrid_test"

print("Hybrid search clients initialized!")

# User search query
query = "OOMKilled memory limit exceeded"

# Generate dense query embedding using Gemini
response = gemini_client.models.embed_content(
    model="gemini-embedding-001",
    contents=query,
    config=types.EmbedContentConfig(
        task_type="RETRIEVAL_QUERY",
        output_dimensionality=768
    )
)

dense_query = response.embeddings[0].values

# Generate sparse query embedding using BM25
sparse_query = list(
    sparse_model.query_embed(query)
)[0]

print("\nQuery:", query)
print("Dense query dimensions:", len(dense_query))
print("Sparse query indices:", len(sparse_query.indices))
print("Sparse query values:", len(sparse_query.values))

metadata_filter = models.Filter(
    must=[
        models.FieldCondition(
            key="topic",
            match=models.MatchValue(
                value="CrashLoopBackOff"
            )
        )
    ]
)

# Dense-only search

dense_results = qdrant_client.query_points(
    collection_name=collection_name,
    query=dense_query,
    using="dense",
    # query_filter=metadata_filter,
    limit=3,
    with_payload=True
).points

print("\n========== DENSE SEARCH RESULTS ==========")

for result in dense_results:
    print("\nTopic:", result.payload["topic"])
    print("Score:", round(result.score, 4))
    print("Text:", result.payload["text"][:150])


# Sparse-only search
sparse_results = qdrant_client.query_points(
    collection_name=collection_name,
    query=models.SparseVector(
        indices=sparse_query.indices.tolist(),
        values=sparse_query.values.tolist()
    ),
    using="sparse",
    # query_filter=metadata_filter,
    limit=3,
    with_payload=True
).points

print("\n========== SPARSE SEARCH RESULTS ==========")

for result in sparse_results:
    print("\nTopic:", result.payload["topic"])
    print("Score:", round(result.score, 4))
    print("Text:", result.payload["text"][:150])

# Reciprocal Rank Fusion
def reciprocal_rank_fusion(
    dense_results,
    sparse_results,
    k=60
):
    fused_scores = {}

    # Process dense and sparse rankings
    for results in [dense_results, sparse_results]:

        for rank, result in enumerate(results, start=1):

            point_id = result.id

            if point_id not in fused_scores:
                fused_scores[point_id] = {
                    "score": 0,
                    "payload": result.payload
                }

            fused_scores[point_id]["score"] += (
                1 / (k + rank)
            )

    # Sort documents by combined RRF score
    ranked_results = sorted(
        fused_scores.items(),
        key=lambda item: item[1]["score"],
        reverse=True
    )

    return ranked_results

# Combine dense and sparse results
hybrid_results = reciprocal_rank_fusion(
    dense_results,
    sparse_results
)

print("\n========== HYBRID RRF RESULTS ==========")

for rank, (point_id, result) in enumerate(
    hybrid_results, start=1
):
    print("\nRank:", rank)
    print("Point ID:", point_id)
    print("Topic:", result["payload"]["topic"])
    print("RRF Score:", round(result["score"], 6))