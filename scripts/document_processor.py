
import re
from pathlib import Path


def load_document(file_path):
    """Load a text document and return its content."""
    file_path = Path(file_path)

    with open(file_path, "r", encoding="utf-8") as file:
        return file.read()


def chunk_document(document_text):
    """Split a document into topic-based chunks."""

    headings = list(
        re.finditer(r"(?m)^\d+\.\s+.+$", document_text)
    )

    if not headings:
        raise ValueError("No numbered section headings found.")

    document_title = document_text[:headings[0].start()].strip()
    chunk_records = []

    for index, heading in enumerate(headings):

        start = heading.start()

        if index + 1 < len(headings):
            end = headings[index + 1].start()
        else:
            end = len(document_text)

        section_text = document_text[start:end].strip()
        topic = heading.group().split(". ", 1)[1].strip()

        chunk_text = f"{document_title}\n\n{section_text}"

        chunk_records.append({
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
        })

    return chunk_records
