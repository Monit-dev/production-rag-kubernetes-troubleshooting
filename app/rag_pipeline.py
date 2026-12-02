import os

from dotenv import load_dotenv
from fastembed import SparseTextEmbedding
from google import genai
from qdrant_client import QdrantClient
from sentence_transformers import CrossEncoder


load_dotenv()


def initialize_rag_components():

    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is missing")

    client = genai.Client(api_key=api_key)

    qdrant_client = QdrantClient(
    url=os.getenv("QDRANT_URL", "http://localhost:6333")
    )

    sparse_model = SparseTextEmbedding(
        model_name="Qdrant/bm25"
    )

    reranker = CrossEncoder(
        "cross-encoder/ms-marco-MiniLM-L6-v2",
        device="cpu"
    )

    return {
        "gemini_client": client,
        "qdrant_client": qdrant_client,
        "sparse_model": sparse_model,
        "reranker": reranker,
        "collection_name": "kubernetes_hybrid_v2"
    }


def reciprocal_rank_fusion(
    dense_results,
    sparse_results,
    k=60
):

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

def retrieve_candidates(query, components):

    from google.genai import types
    from qdrant_client import models

    client = components["gemini_client"]
    qdrant_client = components["qdrant_client"]
    sparse_model = components["sparse_model"]
    collection_name = components["collection_name"]

    # Generate dense query embedding
    response = client.models.embed_content(
        model="gemini-embedding-001",
        contents=query,
        config=types.EmbedContentConfig(
            task_type="RETRIEVAL_QUERY",
            output_dimensionality=768
        )
    )

    query_embedding = response.embeddings[0].values

    # Generate sparse query embedding
    sparse_query = list(
        sparse_model.query_embed(query)
    )[0]

    # Dense retrieval
    dense_results = qdrant_client.query_points(
        collection_name=collection_name,
        query=query_embedding,
        using="dense",
        limit=3,
        with_payload=True
    )

    # Sparse retrieval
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

    # RRF fusion
    hybrid_results = reciprocal_rank_fusion(
        dense_results.points,
        sparse_results.points
    )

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

    return candidates

def rerank_candidates(query, candidates, components):

    reranker = components["reranker"]

    if not candidates:
        return []

    pairs = [
        (query, candidate["text"])
        for candidate in candidates
    ]

    scores = reranker.predict(pairs)

    for candidate, score in zip(candidates, scores):
        candidate["rerank_score"] = float(score)

    candidates.sort(
        key=lambda item: item["rerank_score"],
        reverse=True
    )

    return candidates


def generate_rag_answer(query, candidates, components):

    from google.genai import types

    client = components["gemini_client"]

    if not candidates:
        return {
            "answer": "No relevant information was found in the knowledge base.",
            "sources": [],
            "status": "no_context"
        }

    # Relevance validation
    IRRELEVANT_THRESHOLD = -6.0
    RELEVANT_THRESHOLD = 0.0

    best_score = candidates[0]["rerank_score"]

    if best_score < IRRELEVANT_THRESHOLD:
        return {
            "answer": (
                "The knowledge base does not contain sufficiently "
                "relevant information to answer this question."
            ),
            "sources": [],
            "status": "rejected"
        }

    if best_score < RELEVANT_THRESHOLD:
        status = "partially_supported"
    else:
        status = "answered"

    # Select top-ranked context
    TOP_K_CONTEXT = 1

    selected_candidates = candidates[:TOP_K_CONTEXT]

    context_parts = []
    source_references = []

    for candidate in selected_candidates:

        context_parts.append(candidate["text"])

        source_references.append({
            "source": candidate["source"],
            "topic": candidate["topic"],
            "chunk_index": candidate["chunk_index"],
            "score": candidate["rrf_score"],
            "rerank_score": round(
                candidate["rerank_score"], 4
            )
        })

    context = "\n\n".join(context_parts)

    # Build RAG prompt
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

    # Generate answer using Gemini
    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt,
        config=types.GenerateContentConfig(
            max_output_tokens=2048,
            thinking_config=types.ThinkingConfig(
                thinking_budget=256
            )
        )
    )

    answer = response.text or (
        "Gemini did not return a text response."
    )

    return {
        "answer": answer,
        "sources": source_references,
        "status": status
    }


def get_rag_answer(query, components):

    # Step 1: Hybrid retrieval
    candidates = retrieve_candidates(
        query,
        components
    )

    # Step 2: CrossEncoder reranking
    candidates = rerank_candidates(
        query,
        candidates,
        components
    )

    # Step 3: Relevance validation and generation
    result = generate_rag_answer(
        query,
        candidates,
        components
    )

    return result
