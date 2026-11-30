import re
from pathlib import Path
from langchain_text_splitters import RecursiveCharacterTextSplitter


# Function 1: Load the document
def load_document(file_path):
    """
    Load a text document and return its content.
    """

    file_path = Path(file_path)

    with open(file_path, "r", encoding="utf-8") as file:
        document_text = file.read()

    return document_text


# Function 2: Split the document into chunks
def chunk_document(document_text):
    """
    Split a document into topic-based chunks.
    """

    # Find numbered section headings
    headings = list(
        re.finditer(r"(?m)^\d+\.\s+.+$", document_text)
    )

    document_title = document_text[:headings[0].start()].strip()

    chunk_records = []

    for index, heading in enumerate(headings):

        # Find where this section ends
        start = heading.start()

        if index + 1 < len(headings):
            end = headings[index + 1].start()
        else:
            end = len(document_text)

        section_text = document_text[start:end].strip()

        topic = heading.group().split(". ", 1)[1].strip()

        # Keep the document title with each section
        chunk_text = f"{document_title}\n\n{section_text}"

        record = {
            "text": chunk_text,
            "metadata": {
                "document_id": "k8s-guide-001",
                "source": "kubernetes_troubleshooting.txt",
                "chunk_index": index + 1,
                "total_chunks": len(headings),
                "platform": "Kubernetes",
                "content_type": "text/plain",
                "topic": topic
            }
        }

        chunk_records.append(record)

    return chunk_records


# Main execution: Test the functions
if __name__ == "__main__":

    document = load_document(
        "data/raw/kubernetes_troubleshooting.txt"
    )

    chunks = chunk_document(document)

    print("Document loaded successfully!")
    print("Total characters:", len(document))
    print("Total chunks:", len(chunks))

    for record in chunks:
        print("\nMetadata:", record["metadata"])
        print("Text:", record["text"][:150])
        print("-" * 50)
