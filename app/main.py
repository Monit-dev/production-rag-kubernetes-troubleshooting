
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from google.genai.errors import APIError, ClientError, ServerError

from app.schemas import QuestionRequest
from app.rag_pipeline import initialize_rag_components, get_rag_answer


# Configure application logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s"
)

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):

    logger.info("Initializing RAG components...")

    try:
        app.state.rag_components = initialize_rag_components()
        logger.info("RAG components initialized successfully!")

    except Exception:
        logger.exception("Failed to initialize RAG components")
        raise

    yield

    logger.info("Shutting down RAG application...")

    app.state.rag_components["qdrant_client"].close()

    logger.info("RAG application shut down successfully.")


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

    components = getattr(app.state, "rag_components", None)

    if not components:
        logger.error("Health check failed: RAG components are not initialized")
        raise HTTPException(
            status_code=503,
            detail="RAG components are not initialized"
        )

    try:
        components["qdrant_client"].get_collections()

    except Exception:
        logger.exception("Health check failed: Qdrant is unavailable")
        raise HTTPException(
            status_code=503,
            detail="Qdrant is unavailable"
        )

    return {
        "status": "healthy",
        "checks": {
            "rag_components": "healthy",
            "qdrant": "healthy"
        }
    }


@app.post("/ask")
def ask_question(request: QuestionRequest):

    logger.info("Received RAG question")

    try:
        components = app.state.rag_components

        result = get_rag_answer(
            request.question,
            components
        )

        logger.info(
            "RAG request completed with status: %s",
            result["status"]
        )

        return {
            "question": request.question,
            "answer": result["answer"],
            "sources": result["sources"],
            "status": result["status"]
        }

    except ServerError:
        logger.exception("Gemini server error while processing RAG request")
        raise HTTPException(
            status_code=503,
            detail="The AI service is temporarily unavailable. Please try again later."
        )

    except ClientError:
        logger.exception("Gemini client error while processing RAG request")
        raise HTTPException(
            status_code=502,
            detail="The AI service could not process the request."
        )

    except APIError:
        logger.exception("Gemini API error while processing RAG request")
        raise HTTPException(
            status_code=502,
            detail="An error occurred while communicating with the AI service."
        )

    except Exception:
        logger.exception("Unexpected RAG request failure")
        raise HTTPException(
            status_code=500,
            detail="Internal server error while processing the question"
        )
