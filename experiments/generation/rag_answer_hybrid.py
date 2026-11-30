
import os
import time
from fastembed import SparseTextEmbedding
from qdrant_client import models
from dotenv import load_dotenv
from google import genai
from google.genai import types
from qdrant_client import QdrantClient
from sentence_transformers import CrossEncoder


# Step 1: Load environment variables
load_dotenv()

# Step 2: Initialize Gemini
client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY")
)

# Step 3: Connect to Qdrant
qdrant_client = QdrantClient(
    url="http://localhost:6333"
)

sparse_model = SparseTextEmbedding(
    model_name="Qdrant/bm25"
)

print("Sparse BM25 model initialized!")

collection_name = "kubernetes_hybrid_v2"

print("Loading CrossEncoder model...")

reranker = CrossEncoder(
    "cross-encoder/ms-marco-MiniLM-L6-v2",
    device="cpu"
)

print("CrossEncoder loaded successfully!")

def reciprocal_rank_fusion(dense_results, sparse_results, k=60):

    fused_scores = {}

    for results in [dense_results, sparse_results]:

        for rank, result in enumerate(results, start=1):

            point_id = result.id

            if point_id not in fused_scores:
                fused_scores[point_id] = {
                    "score": 0,
                    "payload": result.payload
                }

            fused_scores[point_id]["score"] += 1 / (k + rank)

    ranked_results = sorted(
        fused_scores.items(),
        key=lambda item: item[1]["score"],
        reverse=True
    )

    return ranked_results

# Step 4: Get the user's question
query = input("\nEnter your Kubernetes question: ").strip()

# Step 5: Generate query embedding

start_time = time.perf_counter()

response = client.models.embed_content(
    model="gemini-embedding-001",
    contents=query,
    config=types.EmbedContentConfig(
        task_type="RETRIEVAL_QUERY",
        output_dimensionality=768
    )
)

print("Embedding time:", round(time.perf_counter() - start_time, 2), "seconds")

query_embedding = response.embeddings[0].values
# Generate sparse query embedding using BM25

sparse_query = list(
    sparse_model.query_embed(query)
)[0]

print("Dense vector dimensions:", len(query_embedding))
print("Sparse vector indices:", len(sparse_query.indices))
print("Sparse vector values:", len(sparse_query.values))

# Step 6: Retrieve relevant chunks from Qdrant

start_time = time.perf_counter()

search_results = qdrant_client.query_points(
    collection_name=collection_name,
    query=query_embedding,
    using="dense",
    limit=3,
    with_payload=True
)

print(
    "Dense retrieval time:",
    round(time.perf_counter() - start_time, 2),
    "seconds"
)

# Sparse retrieval using BM25

start_time = time.perf_counter()

sparse_results = qdrant_client.query_points(
    collection_name=collection_name,
    query=models.SparseVector(
        indices=sparse_query.indices.tolist(),
        values=sparse_query.values.tolist()
    ),
    using="sparse",
    limit=3,
    with_payload=True
)

print(
    "Sparse retrieval time:",
    round(time.perf_counter() - start_time, 2),
    "seconds"
)

print("\nSparse retrieval results:")

for result in sparse_results.points:
    print(
        "Topic:", result.payload["topic"],
        "| Score:", round(result.score, 4)
    )
# Step 7: Combine dense and sparse results using RRF

hybrid_results = reciprocal_rank_fusion(
    search_results.points,
    sparse_results.points
)

print("\nRRF hybrid retrieval results:")

candidates = []

for point_id, result in hybrid_results:

    payload = result["payload"]

    candidates.append({
        "point_id": point_id,
        "text": payload["text"],
        "source": payload["source"],
        "chunk_index": payload["chunk_index"],
        "topic": payload["topic"],
        "rrf_score": result["score"]
    })

    print(
        f"Topic: {payload['topic']} | "
        f"RRF Score: {result['score']:.5f}"
    )


# Step 8: Rerank accepted candidates

if candidates:

    pairs = [
        (query, candidate["text"])
        for candidate in candidates
    ]

    start_time = time.perf_counter()

    rerank_scores = reranker.predict(pairs)

    print("Reranking time:", round(time.perf_counter() - start_time, 2), "seconds")

    for candidate, score in zip(candidates, rerank_scores):
        candidate["rerank_score"] = float(score)

    candidates.sort(
        key=lambda item: item["rerank_score"],
        reverse=True
    )

    print("\nCross-Encoder reranking results:")

    for rank, candidate in enumerate(candidates, start=1):
        print(f"\nRank: {rank}")
        print(f"Source: {candidate['source']}")
        print(f"Chunk: {candidate['chunk_index']}")
        print(f"RRF score: {candidate['rrf_score']:.5f}")
        print(f"Cross-Encoder score: {candidate['rerank_score']:.4f}")

# Step 8.1: Validate retrieval relevance

IRRELEVANT_THRESHOLD = -6.0
RELEVANT_THRESHOLD = 0.0

if candidates:
    best_score = candidates[0]["rerank_score"]

    print("\nRelevance Check:")
    print(f"Best Cross-Encoder score: {best_score:.4f}")

    if best_score < IRRELEVANT_THRESHOLD:
        print("\nQuery rejected: Retrieved documents are not sufficiently relevant.")
        print("No Gemini generation will be performed.")
        exit()

    elif best_score < RELEVANT_THRESHOLD:
        print("\nPartially relevant context detected.")
        print("Gemini will generate an answer with the available context.")
        print("The answer must acknowledge missing information.")

    else:
        print("\nQuery accepted: Relevant context found.")

# Step 9: Prepare context and source references

# Select only the top-ranked retrieved chunks
TOP_K_CONTEXT = 1
selected_candidates = candidates[:TOP_K_CONTEXT]

context_parts = []
source_references = []

for candidate in selected_candidates:

    context_parts.append(candidate["text"])

    source_references.append({
        "source": candidate["source"],
        "chunk_index": candidate["chunk_index"],
        "score": candidate["rrf_score"],
        "rerank_score": round(candidate["rerank_score"], 4)
    })

if not context_parts:
    print("\nNo sufficiently relevant information found.")
    exit()

context = "\n\n".join(context_parts)

print(f"\nSelected context chunks: {len(selected_candidates)}")


# Step 10: Build the RAG prompt

prompt = f"""
You are an experienced Kubernetes troubleshooting assistant.

Answer the user's question using only the supplied context.

Instructions:
1. Explain the problem clearly.
2. Include relevant causes from the context.
3. Include troubleshooting commands when available.
4. Explain what the commands help investigate.
5. Do not invent commands or technical details.
6. If the context does not contain enough information,
   clearly say so.

Context:
{context}

Question:
{query}

Answer:
"""
# Step 11: Generate an answer using Gemini

start_time = time.perf_counter()

response = client.models.generate_content(
    model="gemini-3.6-flash",
    contents=prompt,
    config=types.GenerateContentConfig(
    max_output_tokens=2048,
    thinking_config=types.ThinkingConfig(
        thinking_budget=256
    )
    )
)

print("Gemini generation time:", round(time.perf_counter() - start_time, 2), "seconds")
print("\nDEBUG - Gemini response metadata")

print("Finish reason:", response.candidates[0].finish_reason)
print("Usage metadata:", response.usage_metadata)
print("Generated text length:", len(response.text or ""))

# Step 12: Display the generated answer
print("\n" + "=" * 50)
print("RAG GENERATED ANSWER")
print("=" * 50)

print(response.text)

# Display source citations
print("\nSources:")

for source in source_references:
    print(
        f"- {source['source']} "
        f"(Chunk {source['chunk_index']}, "
        f"Score: {source['score']})"
    )
