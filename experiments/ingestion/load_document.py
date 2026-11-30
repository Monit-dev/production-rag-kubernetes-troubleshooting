from pathlib import Path

# Define the document location
file_path = Path("data/raw/kubernetes_troubleshooting.txt")

# Read the document
with open(file_path, "r", encoding="utf-8") as file:
    document_text = file.read()

# Display the extracted content
print("Document loaded successfully!")
print("Total characters:", len(document_text))

print("\nDocument Content:\n")
print(document_text)