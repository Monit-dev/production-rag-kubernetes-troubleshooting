import os
from dotenv import load_dotenv
from google import genai
from google.genai import types
from qdrant_client import QdrantClient
from qdrant_client.models import Filter, FieldCondition, MatchValue

# Load API key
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

# User question
query = "Why is my pod stuck waiting for a node?"


# Generate embedding for the user query
response = client.models.embed_content(
    model="gemini-embedding-001",
    contents=query,
    config=types.EmbedContentConfig(
        task_type="RETRIEVAL_QUERY",
        output_dimensionality=768
    )
)

query_embedding = response.embeddings[0].values

print("Query embedding generated!")
print("Vector dimensions:", len(query_embedding))

# query_filter = Filter(
#     must=[
#         FieldCondition(
#             key="topic",
#             match=MatchValue(value="CrashLoopBackOff")
#         )
#     ]
# )

# Search Qdrant
search_results = qdrant_client.query_points(
    collection_name=collection_name,
    query=query_embedding,
    # query_filter=query_filter,
    limit=3,
    with_payload=True
)

print("\nSemantic search results:")

for result in search_results.points:
    print("\nPoint ID:", result.id)
    print("Similarity score:", result.score)
    print("Source:", result.payload["source"])
    print("Text:", result.payload["text"][:300])
    print("-" * 50)