
from pathlib import Path
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Read the document
file_path = Path("data/raw/kubernetes_troubleshooting.txt")

with open(file_path, "r", encoding="utf-8") as file:
    document_text = file.read()

# Configure the text splitter
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100,
    separators=["\n\n", "\n", " ", ""]
)

# Generate chunks
chunks = text_splitter.split_text(document_text)

# Attach metadata to each chunk
chunk_records = []

for index, chunk in enumerate(chunks):
    metadata = {
        "document_id": "k8s-guide-001",
        "source": file_path.name,
        "chunk_index": index + 1,
        "total_chunks": len(chunks),
        "platform": "Kubernetes",
        "content_type": "text/plain"
    }

    chunk_record = {
        "text": chunk,
        "metadata": metadata
    }

    chunk_records.append(chunk_record)

# Display the chunk records
print("Total chunk records:", len(chunk_records))

for record in chunk_records:
    print("\nMetadata:", record["metadata"])
    print("Text:", record["text"][:150])
    print("-" * 50)
