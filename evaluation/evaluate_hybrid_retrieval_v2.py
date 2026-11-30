import os

from dotenv import load_dotenv
from google import genai
from google.genai import types
from sentence_transformers import CrossEncoder
from fastembed import SparseTextEmbedding
from qdrant_client import QdrantClient, models

from evaluation.evaluation_dataset import evaluation_queries
# --------------------------------------------------
# 1. Load environment variables
# --------------------------------------------------

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("GEMINI_API_KEY not found in .env file")


# --------------------------------------------------
# 2. Initialize clients and models
# --------------------------------------------------

gemini_client = genai.Client(api_key=api_key)

sparse_model = SparseTextEmbedding(
    model_name="Qdrant/bm25"
)

qdrant_client = QdrantClient(
    url="http://localhost:6333"
)

collection_name = "kubernetes_hybrid_v2"

print("Hybrid evaluation environment initialized!")
print("Total evaluation queries:", len(evaluation_queries))

# Initialize CrossEncoder reranker
print("Loading CrossEncoder model...")

reranker = CrossEncoder(
    "cross-encoder/ms-marco-MiniLM-L6-v2",
    device="cpu"
)

print("CrossEncoder loaded successfully!")
# --------------------------------------------------
# 3. Reciprocal Rank Fusion function
# --------------------------------------------------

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

            fused_scores[point_id]["score"] += (
                1 / (k + rank)
            )

    ranked_results = sorted(
        fused_scores.items(),
        key=lambda item: item[1]["score"],
        reverse=True
    )

    return ranked_results


# --------------------------------------------------
# Evaluation metric functions
# --------------------------------------------------

def get_topics(results, method):

    if method == "hybrid":
        return [
            result[1]["payload"]["topic"]
            for result in results
        ]

    return [
        result.payload["topic"]
        for result in results
    ]


def calculate_metrics(topics, expected_topic, k=3):

    relevant_ranks = [
        rank
        for rank, topic in enumerate(topics[:k], start=1)
        if topic == expected_topic
    ]

    # Precision@1
    precision_at_1 = (
        1.0 if topics and topics[0] == expected_topic else 0.0
    )

    # Precision@3
    precision_at_3 = len(relevant_ranks) / k

    # Recall@3 (hit rate for our current dataset)
    recall_at_3 = (
        1.0 if relevant_ranks else 0.0
    )

    # Mean Reciprocal Rank for this query
    reciprocal_rank = (
        1.0 / relevant_ranks[0]
        if relevant_ranks else 0.0
    )

    return {
        "precision_at_1": precision_at_1,
        "precision_at_3": precision_at_3,
        "recall_at_3": recall_at_3,
        "reciprocal_rank": reciprocal_rank
    }
# Store evaluation metrics for each retrieval method

metrics_by_category = {
    "supported": {
        "dense": [],
        "sparse": [],
        "hybrid": [],
        "reranked": []
    },
    "partially_supported": {
        "dense": [],
        "sparse": [],
        "hybrid": [],
        "reranked": []
    }
}
relevance_gate_results = []
# --------------------------------------------------
# 4. Evaluate all queries
# --------------------------------------------------

for query_number, item in enumerate(
    evaluation_queries,
    start=1
):

    query_text = item["query"]
    expected_topic = item["expected_topic"]
    category = item["category"]

    print("\n" + "=" * 60)
    print(f"QUERY {query_number}")
    print(f"Query: {query_text}")
    print(f"Expected topic: {expected_topic}")
    print(f"Category: {category}")

    # ----------------------------------------------
    # 4.1 Generate dense query embedding
    # ----------------------------------------------

    response = gemini_client.models.embed_content(
        model="gemini-embedding-001",
        contents=query_text,
        config=types.EmbedContentConfig(
            task_type="RETRIEVAL_QUERY",
            output_dimensionality=768
        )
    )

    dense_query = response.embeddings[0].values


    # ----------------------------------------------
    # 4.2 Generate sparse query embedding
    # ----------------------------------------------

    sparse_query = list(
        sparse_model.query_embed(query_text)
    )[0]


    # ----------------------------------------------
    # 4.3 Dense retrieval
    # ----------------------------------------------

    dense_results = qdrant_client.query_points(
        collection_name=collection_name,
        query=dense_query,
        using="dense",
        limit=3,
        with_payload=True
    ).points


    # ----------------------------------------------
    # 4.4 Sparse retrieval
    # ----------------------------------------------

    sparse_results = qdrant_client.query_points(
        collection_name=collection_name,
        query=models.SparseVector(
            indices=sparse_query.indices.tolist(),
            values=sparse_query.values.tolist()
        ),
        using="sparse",
        limit=3,
        with_payload=True
    ).points


    # ----------------------------------------------
    # 4.5 Display dense results
    # ----------------------------------------------

    print("\n========== DENSE RESULTS ==========")

    for rank, result in enumerate(
        dense_results,
        start=1
    ):
        print(
            f"Rank {rank}: {result.payload['topic']} "
            f"(Score: {result.score:.4f})"
        )


    # ----------------------------------------------
    # 4.6 Display sparse results
    # ----------------------------------------------

    print("\n========== SPARSE RESULTS ==========")

    for rank, result in enumerate(
        sparse_results,
        start=1
    ):
        print(
            f"Rank {rank}: {result.payload['topic']} "
            f"(Score: {result.score:.4f})"
        )


    # ----------------------------------------------
    # 4.7 Generate hybrid RRF results
    # ----------------------------------------------

    hybrid_results = reciprocal_rank_fusion(
        dense_results,
        sparse_results
    )

    print("\n========== HYBRID RRF RESULTS ==========")

    for rank, (point_id, result) in enumerate(
        hybrid_results,
        start=1
    ):
        print(
            f"Rank {rank}: "
            f"{result['payload']['topic']} "
            f"(RRF Score: {result['score']:.6f})"
        )

    # ----------------------------------------------
    # 4.8 CrossEncoder reranking
    # ----------------------------------------------

    print("\n========== CROSSENCODER RERANKED RESULTS ==========")

    rerank_pairs = [
        (
            query_text,
            result["payload"]["text"]
        )
        for point_id, result in hybrid_results
    ]

    if rerank_pairs:
        rerank_scores = reranker.predict(rerank_pairs)
        if query_number == 25:
            print("\n========== QUERY 25 DEBUG ==========")

            for (point_id, result), score in zip(
                hybrid_results,
                rerank_scores
            ):
                print("\nTopic:", result["payload"]["topic"])
                print("RRF Score:", result["score"])
                print("CrossEncoder Score:", float(score))
                print("Document Text:")
                print(result["payload"]["text"])
        for (point_id, result), score in zip(
            hybrid_results,
            rerank_scores
            ):
            result["rerank_score"] = float(score)

        best_rerank_score = float(max(rerank_scores))

        reranked_results = sorted(
            hybrid_results,
            key=lambda item: item[1]["rerank_score"],
            reverse=True
        )
    else:
        best_rerank_score = None
        reranked_results = []

    # # Keep the best CrossEncoder score and its known label
    # # for the separate relevance-gate threshold evaluation.
    # relevance_gate_results.append({
    # "query": query_text,
    # "category": category,
    # "best_score": top_score,
    # "score_margin": score_margin
    # })
    for rank, (point_id, result) in enumerate(
        reranked_results,
        start=1
    ):
        print(
            f"Rank {rank}: "
            f"{result['payload']['topic']} "
            f"(CrossEncoder Score: {result['rerank_score']:.4f})"
        )

    if best_rerank_score is not None:
        print(f"Best CrossEncoder score: {best_rerank_score:.4f}")
    else:
        print("No documents retrieved; no CrossEncoder score available.")
    # ----------------------------------------------
    # Calculate metrics for all retrieval methods
    # ----------------------------------------------

    dense_topics = get_topics(dense_results, "dense")
    sparse_topics = get_topics(sparse_results, "sparse")
    hybrid_topics = get_topics(hybrid_results, "hybrid")
    reranked_topics = get_topics(reranked_results, "hybrid")

    if category in ["supported", "partially_supported"]:

        metrics_by_category[category]["reranked"].append(
            calculate_metrics(reranked_topics, expected_topic)
        )

        metrics_by_category[category]["dense"].append(
            calculate_metrics(dense_topics, expected_topic)
        )

        metrics_by_category[category]["sparse"].append(
            calculate_metrics(sparse_topics, expected_topic)
        )

        metrics_by_category[category]["hybrid"].append(
            calculate_metrics(hybrid_topics, expected_topic)
        )

    else:
        print("\nRetrieval metrics skipped: unsupported query.")

    # Calculate the margin between the top two reranked results
    if len(reranked_results) >= 2:
        top_score = reranked_results[0][1]["rerank_score"]
        second_score = reranked_results[1][1]["rerank_score"]

        score_margin = top_score - second_score
    else:
        top_score = (
            reranked_results[0][1]["rerank_score"]
            if reranked_results else None
        )
        second_score = None
        score_margin = None

    print(f"Top Cross-Encoder score: {top_score}")
    print(f"Second Cross-Encoder score: {second_score}")
    print(f"Score margin: {score_margin}")

    # Store scores for combined relevance-gate evaluation
    relevance_gate_results.append({
        "query": query_text,
        "category": category,
        "best_score": top_score,
        "score_margin": score_margin
    })
    # ----------------------------------------------
    # 4.8 Display embedding information
    # ----------------------------------------------

    print("\nDense dimensions:", len(dense_query))
    print("Sparse indices:", len(sparse_query.indices))
    print("Sparse values:", len(sparse_query.values))


# --------------------------------------------------
# 5. Evaluation completed
# --------------------------------------------------

print("\n" + "=" * 60)
print("HYBRID RETRIEVAL EVALUATION COMPLETED!")
print("Queries evaluated:", len(evaluation_queries))

# --------------------------------------------------
# 6. Final evaluation summary
# --------------------------------------------------

def calculate_average_metrics(metric_list):

    if not metric_list:
        return None

    total = len(metric_list)

    return {
        metric: sum(item[metric] for item in metric_list) / total
        for metric in metric_list[0]
    }

print("\n" + "=" * 70)
print("FINAL RETRIEVAL EVALUATION")
print("=" * 70)

methods = {
    "Dense": "dense",
    "Sparse": "sparse",
    "Hybrid RRF": "hybrid",
    "Hybrid RRF + CrossEncoder": "reranked"
}

for category, category_metrics in metrics_by_category.items():

    print(f"\n{category.upper()} QUERIES")
    print("=" * 50)

    for method_name, method_key in methods.items():

        metrics = category_metrics[method_key]

        averages = calculate_average_metrics(metrics)

        print(f"\n{method_name} RESULTS")
        print("-" * 40)

        print(f"Queries evaluated: {len(metrics)}")
        print(f"Precision@1 : {averages['precision_at_1']:.2%}")
        print(f"Precision@3 : {averages['precision_at_3']:.2%}")
        print(f"Recall@3    : {averages['recall_at_3']:.2%}")
        print(f"MRR         : {averages['reciprocal_rank']:.4f}")

print("\nUnsupported queries are excluded from retrieval metrics.")

# --------------------------------------------------
# 7. Relevance-gate threshold evaluation
# --------------------------------------------------

print("\\n" + "=" * 70)
print("RELEVANCE-GATE EVALUATION")
print("=" * 70)

# Supported and partially supported queries are treated as
# queries that should pass the retrieval relevance gate.
# Unsupported queries should be rejected.
#
# CrossEncoder scores are raw ranking scores, not probabilities.
# A threshold is therefore an experimental decision boundary,
# not a calibrated confidence value.

thresholds = [-10.0, -8.0, -6.0, -5.0, -4.0, -2.0, 0.0]

valid_categories = {"supported", "partially_supported"}
unsupported_category = "unsupported"

for threshold in thresholds:

    true_accepts = 0
    false_rejects = 0
    false_accepts = 0
    true_rejects = 0

    false_reject_queries = []
    false_accept_queries = []

    for result in relevance_gate_results:

        category = result["category"]
        score = result["best_score"]

        # No retrieved document means the gate cannot accept.
        accepted = (
            score is not None
            and score >= threshold
        )

        should_accept = category in valid_categories

        if should_accept and accepted:
            true_accepts += 1

        elif should_accept and not accepted:
            false_rejects += 1
            false_reject_queries.append(result["query"])

        elif category == unsupported_category and accepted:
            false_accepts += 1
            false_accept_queries.append(result["query"])

        elif category == unsupported_category and not accepted:
            true_rejects += 1

    valid_total = true_accepts + false_rejects
    unsupported_total = false_accepts + true_rejects
    total = valid_total + unsupported_total

    valid_accept_rate = (
        true_accepts / valid_total
        if valid_total else 0.0
    )

    unsupported_rejection_rate = (
        true_rejects / unsupported_total
        if unsupported_total else 0.0
    )

    accuracy = (
        (true_accepts + true_rejects) / total
        if total else 0.0
    )

    print(f"\\nThreshold: {threshold:.1f}")
    print("-" * 50)
    print(f"True accepts       : {true_accepts}")
    print(f"False rejects      : {false_rejects}")
    print(f"False accepts      : {false_accepts}")
    print(f"True rejects       : {true_rejects}")
    print(f"Valid-query accept rate       : {valid_accept_rate:.2%}")
    print(f"Unsupported-query reject rate : {unsupported_rejection_rate:.2%}")
    print(f"Overall accuracy              : {accuracy:.2%}")

    if false_reject_queries:
        print("False-rejected queries:")
        for query in false_reject_queries:
            print(f"  - {query}")

    if false_accept_queries:
        print("False-accepted queries:")
        for query in false_accept_queries:
            print(f"  - {query}")

print("\\nNote:")
print(
    "CrossEncoder scores are raw logits. Review false accepts and "
    "false rejects before selecting a threshold."
)
print(
    "A single global threshold may not separate supported and "
    "unsupported queries when their score ranges overlap."
)

# --------------------------------------------------
# 8. Combined relevance-gate evaluation
# --------------------------------------------------

print("\n" + "=" * 70)
print("COMBINED RELEVANCE-GATE EVALUATION")
print("=" * 70)

SCORE_THRESHOLD = -6.0
MARGIN_THRESHOLD = 1.2

true_accepts = 0
false_rejects = 0
false_accepts = 0
true_rejects = 0

false_reject_queries = []
false_accept_queries = []

valid_categories = {"supported", "partially_supported"}

for result in relevance_gate_results:

    category = result["category"]
    score = result["best_score"]
    margin = result["score_margin"]

    # Both conditions must pass.
    accepted = (
        score is not None
        and margin is not None
        and score >= SCORE_THRESHOLD
        and margin >= MARGIN_THRESHOLD
    )

    should_accept = category in valid_categories

    if should_accept and accepted:
        true_accepts += 1

    elif should_accept and not accepted:
        false_rejects += 1
        false_reject_queries.append(result["query"])

    elif category == "unsupported" and accepted:
        false_accepts += 1
        false_accept_queries.append(result["query"])

    elif category == "unsupported" and not accepted:
        true_rejects += 1

valid_total = true_accepts + false_rejects
unsupported_total = false_accepts + true_rejects
total = valid_total + unsupported_total

valid_accept_rate = (
    true_accepts / valid_total
    if valid_total else 0.0
)

unsupported_rejection_rate = (
    true_rejects / unsupported_total
    if unsupported_total else 0.0
)

accuracy = (
    (true_accepts + true_rejects) / total
    if total else 0.0
)

print(f"\nScore threshold  : {SCORE_THRESHOLD}")
print(f"Margin threshold : {MARGIN_THRESHOLD}")
print("-" * 50)

print(f"True accepts       : {true_accepts}")
print(f"False rejects      : {false_rejects}")
print(f"False accepts      : {false_accepts}")
print(f"True rejects       : {true_rejects}")

print(f"Valid-query accept rate       : {valid_accept_rate:.2%}")
print(f"Unsupported-query reject rate : {unsupported_rejection_rate:.2%}")
print(f"Overall accuracy              : {accuracy:.2%}")

if false_reject_queries:
    print("\nFalse-rejected queries:")
    for query in false_reject_queries:
        print(f"  - {query}")

if false_accept_queries:
    print("\nFalse-accepted queries:")
    for query in false_accept_queries:
        print(f"  - {query}")

print("\nCombined relevance-gate evaluation completed.")