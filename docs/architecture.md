# RAG System Architecture

## 1. Overview

The Kubernetes Troubleshooting RAG API uses a hybrid retrieval pipeline to retrieve relevant Kubernetes troubleshooting information and generate grounded answers using Google Gemini.

The architecture combines:

- Dense vector retrieval
- Sparse BM25 retrieval
- Reciprocal Rank Fusion (RRF)
- Cross-Encoder reranking
- Relevance-based context validation
- LLM-based answer generation

The application is exposed through a FastAPI REST interface, with Qdrant acting as the vector database.

## 2. Technology Components

| Component | Implementation |
|---|---|
| API | FastAPI |
| LLM | Gemini 3.6 Flash |
| Dense embeddings | Gemini Embedding 001 |
| Embedding dimensions | 768 |
| Sparse embeddings | FastEmbed BM25 |
| Vector database | Qdrant |
| Hybrid fusion | Reciprocal Rank Fusion |
| Reranking | Cross-Encoder MiniLM |
| Reranking device | CPU |
| API server | Uvicorn |
| Container runtime | Docker Compose |

## 3. High-Level Architecture

```mermaid
flowchart TD
    A[User Question] --> B[FastAPI /ask]
    B --> C[Gemini Query Embedding]
    B --> D[BM25 Query Embedding]

    C --> E[Qdrant Dense Retrieval]
    D --> F[Qdrant Sparse Retrieval]

    E --> G[Reciprocal Rank Fusion]
    F --> G

    G --> H[Cross-Encoder Reranking]
    H --> I[Relevance Validation]

    I -->|Relevant| J[Select Top 1 Chunk]
    I -->|Insufficient or Irrelevant| K[Controlled Response]

    J --> L[Gemini Answer Generation]
    L --> M[Answer and Source References]
    K --> M
    M --> N[API Response]
```

## 4. Application Initialization

The RAG components are initialized through FastAPI's lifespan mechanism.

At application startup:

1. Load environment variables.
2. Validate the Gemini API key.
3. Initialize the Gemini client.
4. Connect to Qdrant at `localhost:6333`.
5. Initialize the FastEmbed BM25 model.
6. Load the Cross-Encoder model on CPU.
7. Store the initialized components for reuse across API requests.

The initialized components include:

- Gemini client
- Qdrant client
- Sparse embedding model
- Cross-Encoder reranker
- Qdrant collection name

At application shutdown, the Qdrant client is closed.

## 5. Retrieval Pipeline

### 5.1 Dense Retrieval

The incoming question is converted into a dense vector using:

`gemini-embedding-001`

Configuration:

- Task type: `RETRIEVAL_QUERY`
- Output dimensions: 768
- Retrieval limit: 3

Qdrant searches the collection using the `dense` vector field.

### 5.2 Sparse Retrieval

The same question is converted into a sparse representation using:

`Qdrant/bm25`

Qdrant searches the `sparse` vector field and retrieves the top 3 results.

Sparse retrieval helps identify keyword and terminology matches.

### 5.3 Reciprocal Rank Fusion

Dense and sparse results are combined using Reciprocal Rank Fusion.

The implementation uses:

`k = 60`

The RRF contribution for a result at rank \(r\) is:

\[
\frac{1}{k+r}
\]

Contributions from both retrieval lists are accumulated for matching Qdrant point IDs.

The results are sorted by their fused scores.

### 5.4 Cross-Encoder Reranking

The fused candidates are passed to:

`cross-encoder/ms-marco-MiniLM-L6-v2`

The model evaluates each query-document pair and assigns a relevance score.

Candidates are sorted in descending order of their Cross-Encoder scores.

The model runs on CPU.

## 6. Relevance Validation

The application uses the highest Cross-Encoder score to determine the response status.

| Best Cross-Encoder score | Status | Behaviour |
|---|---|---|
| Below -6.0 | `rejected` | Return a controlled insufficient-information response |
| -6.0 to below 0.0 | `partially_supported` | Generate an answer with limited-context status |
| 0.0 or higher | `answered` | Generate an answer |

If no candidates are retrieved, the application returns:

`no_context`

Important: Cross-Encoder scores are raw model outputs, not probabilities. The thresholds are application-specific heuristics and should not be interpreted as calibrated confidence levels.

## 7. Context Selection and Answer Generation

After relevance validation, the application selects:

`TOP_K_CONTEXT = 1`

Only the highest-ranked candidate is included in the generation context.

The Gemini generation model is:

`gemini-3.6-flash`

The prompt instructs the model to:

1. Explain the Kubernetes problem clearly.
2. Use causes supported by the supplied context.
3. Include relevant troubleshooting commands when available.
4. Explain what the commands investigate.
5. Avoid inventing technical details.
6. State clearly when the context is insufficient.

Generation configuration:

- Maximum output tokens: 2048
- Thinking budget: 256

The application returns the generated answer, source references and response status.

## 8. API Response Structure

The `/ask` endpoint returns:

- `question`: submitted user question
- `answer`: generated or controlled response
- `sources`: selected source metadata
- `status`: relevance and response classification

Each selected source contains:

- `source`
- `topic`
- `chunk_index`
- `score`: RRF score
- `rerank_score`: Cross-Encoder score

The API request is validated using Pydantic. Questions must contain between 3 and 1000 characters.

## 9. Data Persistence

Qdrant runs through Docker Compose.

The configuration exposes:

- Port 6333 for HTTP
- Port 6334 for gRPC

The Qdrant storage directory is backed by the external Docker volume:

`qdrant_storage`

The application uses the collection:

`kubernetes_hybrid_v2`

This allows Qdrant data to persist independently of the container lifecycle.

## 10. Current Architecture Limitations

- The knowledge base currently contains four Kubernetes troubleshooting topics.
- The application retrieves at most three results from each retrieval method.
- Only one reranked chunk is used for answer generation.
- Relevance thresholds are heuristic and can misclassify some unsupported questions.
- The current Qdrant connection and Gemini client configuration target local development.
- The health endpoint does not perform dependency health checks.
- Authentication, rate limiting, production observability and cloud deployment are not yet implemented.

## 11. Future Architecture Improvements

Potential improvements include:

- Multi-document ingestion and stable point ID generation.
- Improved unsupported-query detection.
- Dependency-aware health checks.
- API authentication and rate limiting.
- Structured logging and tracing.
- Dockerized FastAPI deployment.
- Azure deployment with managed secrets and monitoring.
- Automated integration and regression testing.

---

**Architecture status:** Core hybrid RAG pipeline and local FastAPI integration implemented. Cloud deployment and production hardening remain future work.