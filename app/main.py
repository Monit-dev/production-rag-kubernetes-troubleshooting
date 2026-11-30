
from contextlib import asynccontextmanager

from fastapi import FastAPI
from app.schemas import QuestionRequest
from app.rag_pipeline import initialize_rag_components, get_rag_answer


@asynccontextmanager
async def lifespan(app: FastAPI):

    print("Initializing RAG components...")

    app.state.rag_components = initialize_rag_components()

    print("RAG components initialized successfully!")

    yield

    # Close Qdrant connection during application shutdown
    app.state.rag_components["qdrant_client"].close()

    print("RAG application shut down.")


app = FastAPI(
    title="Kubernetes RAG API",
    description="Production-oriented Kubernetes troubleshooting API",
    version="1.0.0",
    lifespan=lifespan
)


@app.get("/")
def home():
    return {
        "message": "Kubernetes RAG API is running!"
    }


@app.get("/health")
def health():
    return {
        "status": "healthy"
    }


@app.post("/ask")
def ask_question(request: QuestionRequest):

    components = app.state.rag_components

    result = get_rag_answer(
        request.question,
        components
    )

    return {
        "question": request.question,
        "answer": result["answer"],
        "sources": result["sources"],
        "status": result["status"]
    }
