# Kubernetes Troubleshooting RAG API

A production-oriented Retrieval-Augmented Generation (RAG) application that answers Kubernetes troubleshooting questions using dense retrieval, BM25 sparse retrieval, hybrid search, Reciprocal Rank Fusion (RRF), and Cross-Encoder reranking.

Built with **Python, FastAPI, Google Gemini, Qdrant and Sentence Transformers**.

## Project Overview

Kubernetes troubleshooting often requires engineers to search through documentation, identify relevant information, and determine the right diagnostic commands.

This project explores how a RAG pipeline can retrieve relevant troubleshooting knowledge and generate grounded answers with source references.

The current knowledge base covers four Kubernetes troubleshooting topics:

- CrashLoopBackOff
- ImagePullBackOff
- Pending Pods
- OOMKilled

The application exposes a REST API through FastAPI.

## Architecture

The application follows this retrieval and generation workflow:

1. Receive a Kubernetes troubleshooting question through the API.
2. Generate a dense query embedding using Gemini.
3. Generate a sparse BM25 representation.
4. Retrieve the top three candidates using dense and sparse retrieval from Qdrant.
5. Combine retrieval rankings using Reciprocal Rank Fusion (RRF).
6. Rerank the fused candidates using a Cross-Encoder.
7. Apply relevance checks and select the top-ranked context chunk.
8. Generate a grounded answer using Gemini.
9. Return the answer, source information and response status.

For more details, see [Architecture Documentation](docs/architecture.md).

## Technology Stack

| Component | Technology |
|---|---|
| Language | Python 3.14 |
| API framework | FastAPI |
| LLM | Google Gemini |
| Dense embeddings | Gemini `gemini-embedding-001` |
| Embedding dimensions | 768 |
| Sparse retrieval | FastEmbed BM25 |
| Vector database | Qdrant |
| Hybrid ranking | Reciprocal Rank Fusion |
| Reranking | Sentence Transformers Cross-Encoder |
| Reranker model | `cross-encoder/ms-marco-MiniLM-L6-v2` |
| Containerization | Docker Compose |
| API server | Uvicorn |

## Project Structure

```text
production-rag/
│
├── app/
│   ├── __init__.py
│   ├── main.py
│   ├── rag_pipeline.py
│   └── schemas.py
│
├── scripts/
│   ├── __init__.py
│   ├── connect_qdrant.py
│   ├── create_hybrid_collection.py
│   ├── document_processor.py
│   ├── hybrid_ingest.py
│   └── verify_persistence.py
│
├── evaluation/
│   ├── evaluation_dataset.py
│   ├── evaluate_hybrid_retrieval.py
│   ├── evaluate_hybrid_retrieval_backup.py
│   ├── evaluate_hybrid_retrieval_v2.py
│   └── evaluate_hybrid_retrieval_v2_result.txt
│
├── experiments/
│   ├── chunking/
│   ├── embeddings/
│   ├── generation/
│   ├── ingestion/
│   ├── reranking/
│   └── retrieval/
│
├── data/
│   └── raw/
│       └── kubernetes_troubleshooting.txt
│
├── docs/
│   ├── architecture.md
│   └── setup.md
│
├── .gitignore
├── docker-compose.yml
└── requirements.txt
```

## Getting Started

For detailed installation instructions, see [Local Development Setup](docs/setup.md).

### Prerequisites

- Python 3.14
- Docker Desktop
- Git
- Google Gemini API key

### 1. Clone the repository

```powershell
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd production-rag
```

### 2. Create a virtual environment

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Configure environment variables

Create a `.env` file in the project root:

```env
GEMINI_API_KEY=your_gemini_api_key
```

Never commit your `.env` file or expose API keys.

### 5. Start Qdrant

Ensure Docker Desktop is running.

Create the persistent Docker volume if it does not already exist:

```powershell
docker volume create qdrant_storage
```

Start Qdrant:

```powershell
docker compose up -d
```

Verify Qdrant:

```powershell
Invoke-RestMethod http://localhost:6333/healthz
```

### 6. Create the collection

```powershell
python scripts\create_hybrid_collection.py
```

The application uses the Qdrant collection:

```text
kubernetes_hybrid_v2
```

The collection supports:

- Dense vectors: 768 dimensions, cosine similarity.
- Sparse vectors: BM25 with IDF modifier.

### 7. Ingest the source document

Ensure your Gemini API key is configured in `.env`.

```powershell
python scripts\hybrid_ingest.py
```

This script loads the Kubernetes troubleshooting document, creates chunks, generates dense and sparse embeddings, and stores them in Qdrant.

**Important:** The current ingestion script uses chunk indices as Qdrant point IDs. It is designed around the supplied single source document. Avoid unnecessary ingestion runs, particularly when extending the knowledge base.

### 8. Start the FastAPI application

```powershell
uvicorn app.main:app --reload
```

The API will be available at:

http://127.0.0.1:8000

Interactive API documentation:

http://127.0.0.1:8000/docs

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | API welcome message |
| GET | `/health` | Basic application health response |
| POST | `/ask` | Submit a Kubernetes troubleshooting question |

### Example request

```http
POST /ask
Content-Type: application/json
```

```json
{
  "question": "Why is my Kubernetes pod in CrashLoopBackOff?"
}
```

### Response structure

```json
{
  "question": "Why is my Kubernetes pod in CrashLoopBackOff?",
  "answer": "Generated troubleshooting answer...",
  "sources": [],
  "status": "answered"
}
```

The `sources` array contains source metadata, including the topic, chunk index, RRF score and Cross-Encoder score.

The question must contain between 3 and 1000 characters.

### Response statuses

| Status | Meaning |
|---|---|
| `answered` | Retrieved context passed the application's relevance threshold |
| `partially_supported` | Retrieved context received a limited relevance score |
| `rejected` | Retrieved context was below the rejection threshold |
| `no_context` | No candidates were retrieved |

These statuses reflect application-specific relevance heuristics, not guaranteed factual confidence.

## Retrieval Evaluation

A 30-query evaluation dataset was used to compare four retrieval strategies.

### Results

| Retrieval strategy | P@1 | P@3 | Recall@3 | MRR |
|---|---:|---:|---:|---:|
| Dense | 100% | 33.33% | 100% | 1.0000 |
| Sparse BM25 | 73.33% | 33.33% | 100% | 0.8444 |
| Hybrid RRF | 93.33% | 33.33% | 100% | 0.9667 |
| Hybrid RRF + Cross-Encoder | 80% | 33.33% | 100% | 0.9000 |

### Evaluation observations

- Dense retrieval performed best in this small, four-topic knowledge base.
- Hybrid RRF achieved strong retrieval performance.
- Cross-Encoder reranking did not improve P@1 over dense or hybrid RRF retrieval in this benchmark.
- The results demonstrate why retrieval strategies should be evaluated rather than assumed to improve performance simply because more components are added.

**Metric interpretation:** The evaluation uses one relevant topic label per query. Recall@3 measures whether that topic appears in the top three retrieved results. It does not represent recall across multiple relevant documents.

Unsupported queries are excluded from retrieval metrics.

### Evaluation limitations

- The dataset contains 30 queries.
- The knowledge base covers only four troubleshooting topics.
- Results may change with a larger and more diverse knowledge base.
- The benchmark should not be interpreted as a production-scale quality assessment.

## Known Limitations

- The knowledge base currently covers only four Kubernetes troubleshooting topics.
- The ingestion workflow is designed around a single source document.
- Evaluation results are based on a relatively small dataset.
- Relevance classification thresholds are heuristic. An irrelevant retrieved document can occasionally lead to a `partially_supported` status.
- Cross-Encoder scores are raw model scores, not calibrated probabilities.
- Only one reranked chunk is used for answer generation.
- The `/health` endpoint returns a basic application health response and does not verify dependency availability.
- The current implementation is a local development setup; production deployment, authentication, monitoring and scalability hardening remain future work.

## Future Improvements

- Expand the Kubernetes troubleshooting knowledge base.
- Support multi-document ingestion with stable point ID generation.
- Improve relevance classification and unsupported-query handling.
- Add dependency-aware health checks.
- Add automated API and integration tests.
- Containerize the FastAPI application.
- Deploy the application to Azure.
- Add authentication, observability, structured logging and performance monitoring.

## Learning Outcomes

This project provided hands-on experience with:

- Building an end-to-end RAG pipeline.
- Dense and sparse retrieval.
- Hybrid search and Reciprocal Rank Fusion.
- Cross-Encoder reranking.
- Retrieval evaluation using Precision, Recall and MRR.
- Vector database integration with Qdrant.
- Building REST APIs with FastAPI.
- Managing application lifecycle and dependencies.
- Evaluating retrieval components through measurable experiments.

## Documentation

- [System Architecture](docs/architecture.md)
- [Local Development Setup](docs/setup.md)

---

**Project status:** Core hybrid RAG pipeline and local FastAPI integration implemented. Retrieval evaluation completed. Production hardening and cloud deployment remain future work.
