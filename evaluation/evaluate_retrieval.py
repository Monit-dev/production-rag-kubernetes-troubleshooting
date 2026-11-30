import os
from dotenv import load_dotenv
from google import genai
from google.genai import types
from qdrant_client import QdrantClient

from evaluation_dataset import evaluation_queries

# Load environment variables
load_dotenv()

# Initialize Gemini
client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY")
)

# Connect to Qdrant
qdrant_client = QdrantClient(
    url="http://localhost:6333"
)

collection_name = "kubernetes_rag_v2"

print("Evaluation environment initialized!")
print("Total queries:", len(evaluation_queries))

total_precision_at_1 = 0
total_precision_at_3 = 0
total_recall_at_3 = 0

for item in evaluation_queries:

    query_text = item["query"]
    expected_topic = item["expected_topic"]

    # Generate query embedding
    response = client.models.embed_content(
        model="gemini-embedding-001",
        contents=query_text,
        config=types.EmbedContentConfig(
            task_type="RETRIEVAL_QUERY",
            output_dimensionality=768
        )
    )

    query_embedding = response.embeddings[0].values

    # Retrieve top 3 chunks
    results = qdrant_client.query_points(
        collection_name=collection_name,
        query=query_embedding,
        limit=3,
        with_payload=True
    )
    retrieved_topics = [
        result.payload["topic"]
        for result in results.points
    ]

    relevant_count = retrieved_topics.count(expected_topic)

    precision_at_1 = (
        1 if retrieved_topics and retrieved_topics[0] == expected_topic else 0
    )

    precision_at_3 = relevant_count / 3

    recall_at_3 = (
        1 if expected_topic in retrieved_topics else 0
    )

    total_precision_at_1 += precision_at_1
    total_precision_at_3 += precision_at_3
    total_recall_at_3 += recall_at_3

    print("\nQuery:", query_text)
    print("Expected topic:", expected_topic)

    for rank, result in enumerate(results.points, start=1):
        print(
            f"Rank {rank}: "
            f"{result.payload['topic']} "
            f"(Score: {result.score:.4f})"
        )

total_queries = len(evaluation_queries)

average_precision_at_1 = total_precision_at_1 / total_queries
average_precision_at_3 = total_precision_at_3 / total_queries
average_recall_at_3 = total_recall_at_3 / total_queries

print("\n========== EVALUATION SUMMARY ==========")

print(f"Precision@1: {average_precision_at_1:.2%}")
print(f"Precision@3: {average_precision_at_3:.2%}")
print(f"Recall@3: {average_recall_at_3:.2%}")