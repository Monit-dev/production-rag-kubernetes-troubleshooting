
import os
import time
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

collection_name = "kubernetes_rag_v2"

print("Loading CrossEncoder model...")

reranker = CrossEncoder(
    "cross-encoder/ms-marco-MiniLM-L6-v2",
    device="cpu"
)

print("CrossEncoder loaded successfully!")

# Step 4: Get the user's question
query = "My Kubernetes pod keeps restarting. How can I identify the exact application error and fix the root cause?"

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

# Step 6: Retrieve relevant chunks from Qdrant

start_time = time.perf_counter()

search_results = qdrant_client.query_points(
    collection_name=collection_name,
    query=query_embedding,
    limit=3,
    with_payload=True
)

print("Qdrant retrieval time:", round(time.perf_counter() - start_time, 2), "seconds")

# Step 7: Prepare candidates from Qdrant

similarity_threshold = 0.65

candidates = []

print("\nRetrieved results and similarity scores:")

for result in search_results.points:

    score = result.score

    print("Qdrant score:", round(score, 4))

    if score >= similarity_threshold:

        candidates.append({
            "text": result.payload["text"],
            "source": result.payload["source"],
            "chunk_index": result.payload["chunk_index"],
            "qdrant_score": round(score, 4)
        })

        print("Status: Accepted")

    else:
        print("Status: Rejected")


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
        print(f"Qdrant score: {candidate['qdrant_score']:.4f}")
        print(f"Cross-Encoder score: {candidate['rerank_score']:.4f}")

# Step 9: Prepare context and source references

context_parts = []
source_references = []

for candidate in candidates:

    context_parts.append(candidate["text"])

    source_references.append({
        "source": candidate["source"],
        "chunk_index": candidate["chunk_index"],
        "score": candidate["qdrant_score"],
        "rerank_score": round(candidate["rerank_score"], 4)
    })

if not context_parts:
    print("\nNo sufficiently relevant information found.")
    exit()

context = "\n\n".join(context_parts)

print("\n" + "=" * 50)
print("RETRIEVED CONTEXT")
print("=" * 50)
print(context)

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
