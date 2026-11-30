from pathlib import Path

# Read the document
file_path = Path("data/raw/kubernetes_troubleshooting.txt")

with open(file_path, "r", encoding="utf-8") as file:
    document_text = file.read()


# Define chunking parameters
chunk_size = 500
chunk_overlap = 100

# Calculate the distance between chunk starting positions
step = chunk_size - chunk_overlap

# Split document into chunks
chunks = []

for start in range(0, len(document_text), step):
    end = start + chunk_size

    chunk = document_text[start:end]
    chunks.append(chunk)

    if end >= len(document_text):
        break


# Display chunks
print("Total chunks created:", len(chunks))

for index, chunk in enumerate(chunks):
    print(f"\n--- Chunk {index + 1} ---")
    print("Characters:", len(chunk))
    print(chunk)