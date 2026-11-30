
import os
from dotenv import load_dotenv
from google import genai
from google.genai import types

# Import our existing ingestion functions
from ingest import load_document, chunk_document


# Load API key
load_dotenv()

# Initialize Gemini client
client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY")
)


# Step 1: Load the document
document = load_document(
    "data/raw/kubernetes_troubleshooting.txt"
)

# Step 2: Generate structured chunks
chunk_records = chunk_document(document)


# Step 3: Generate embeddings for every chunk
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

    # Extract the embedding vector
    embedding = response.embeddings[0].values

    # Combine text, metadata and embedding
    embedded_record = {
        "text": record["text"],
        "metadata": record["metadata"],
        "embedding": embedding
    }

    embedded_records.append(embedded_record)


# Step 4: Display results
print("Embedding generation completed!")
print("Total embedded chunks:", len(embedded_records))

for index, record in enumerate(embedded_records, start=1):
    print(f"\nChunk {index}")
    print("Source:", record["metadata"]["source"])
    print("Chunk index:", record["metadata"]["chunk_index"])
    print("Vector dimensions:", len(record["embedding"]))
    print("First 5 vector values:", record["embedding"][:5])
