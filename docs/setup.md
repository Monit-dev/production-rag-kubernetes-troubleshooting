# Local Development Setup

This guide explains how to configure and run the Kubernetes Troubleshooting RAG API locally on Windows.

## 1. Prerequisites

Install the following:

- Python 3.14
- Docker Desktop
- Git
- Google Gemini API key

Ensure Docker Desktop is installed and running before starting Qdrant.

## 2. Clone the Repository

```powershell
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd production-rag
```

Replace the repository URL with your actual GitHub repository URL.

## 3. Create a Python Virtual Environment

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

Upgrade pip:

```powershell
python -m pip install --upgrade pip
```

## 4. Install Dependencies

```powershell
pip install -r requirements.txt
```

## 5. Configure Environment Variables

Create a `.env` file in the project root.

```env
GEMINI_API_KEY=your_gemini_api_key
```

Replace the placeholder with your actual Gemini API key.

**Security:** Never commit `.env` or expose API keys in source code, logs or public repositories.

## 6. Start Qdrant

The project uses Qdrant as its vector database.

The Docker Compose configuration exposes:

- `6333`: HTTP API
- `6334`: gRPC API

### Create the persistent Docker volume

Create the volume if it does not already exist:

```powershell
docker volume create qdrant_storage
```

If you are reusing an existing installation, retain its existing volume to preserve stored data.

### Start Qdrant

```powershell
docker compose up -d
```

Verify the container:

```powershell
docker ps
```

Verify Qdrant health:

```powershell
Invoke-RestMethod http://localhost:6333/healthz
```

Qdrant dashboard:

http://localhost:6333/dashboard

## 7. Create the Qdrant Collection

After Qdrant is running, execute the following command from the project root with the virtual environment activated.

```powershell
python scripts\create_hybrid_collection.py
```

This creates the `kubernetes_hybrid_v2` collection with:

- Dense vectors: 768 dimensions, cosine similarity.
- Sparse vectors: BM25 with IDF modifier.

If the collection already exists, the script leaves it unchanged.

## 8. Ingest the Source Document

Ensure `.env` contains a valid `GEMINI_API_KEY`.

Run:

```powershell
python scripts\hybrid_ingest.py
```

The ingestion script:

- Loads `data/raw/kubernetes_troubleshooting.txt`.
- Splits the document into chunks.
- Generates dense embeddings using Gemini `gemini-embedding-001`.
- Generates sparse embeddings using `Qdrant/bm25`.
- Stores the vectors and metadata in Qdrant.

**Important:** Ingestion writes points using their chunk index as the Qdrant point ID. The current setup is designed around the supplied single source document. Avoid running ingestion unnecessarily; upserts with matching IDs replace existing points.

The application expects a populated collection named:

```text
kubernetes_hybrid_v2
```

For a fresh environment, complete collection creation and document ingestion before starting the API.

Do not delete or recreate a populated collection during routine application startup.

## 9. Start the FastAPI Application

From the project root, with the virtual environment activated:

```powershell
uvicorn app.main:app --reload
```

The API should start at:

http://127.0.0.1:8000

Interactive Swagger documentation:

http://127.0.0.1:8000/docs

## 10. Test the API

### Root endpoint

```powershell
Invoke-RestMethod http://localhost:8000/
```

### Health endpoint

```powershell
Invoke-RestMethod http://localhost:8000/health
```

### Ask endpoint

```powershell
$body = @{
    question = "Why is my Kubernetes pod in CrashLoopBackOff?"
} | ConvertTo-Json

Invoke-RestMethod `
    -Uri http://localhost:8000/ask `
    -Method Post `
    -Content