from pathlib import Path
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Read the document
file_path = Path("data/raw/kubernetes_troubleshooting.txt")

with open(file_path, "r", encoding="utf-8") as file:
    document_text = file.read()


# Configure recursive text splitter
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100,
    separators=["\n\n", "\n", " ", ""]
)

# Split the document
chunks = text_splitter.split_text(document_text)


# Display the results
print("Total chunks created:", len(chunks))

for index, chunk in enumerate(chunks):
    print(f"\n--- Chunk {index + 1} ---")
    print("Characters:", len(chunk))
    print(chunk)