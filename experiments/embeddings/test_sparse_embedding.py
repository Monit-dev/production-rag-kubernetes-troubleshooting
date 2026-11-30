from fastembed import SparseTextEmbedding

# Initialize BM25 model
model = SparseTextEmbedding(
    model_name="Qdrant/bm25"
)

# Sample Kubernetes document
text = [
    "Kubernetes pod was terminated due to OOMKilled memory limit"
]

# Generate sparse embedding
embeddings = list(model.embed(text))

# Display result
vector = embeddings[0]

print("Sparse vector generated successfully!")
print("Indices:", vector.indices[:10])
print("Values:", vector.values[:10])
print("Number of non-zero values:", len(vector.indices))