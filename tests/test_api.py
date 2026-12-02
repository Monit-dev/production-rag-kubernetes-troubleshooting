import pytest
from fastapi.testclient import TestClient

from app.main import app

from unittest.mock import MagicMock, patch
from unittest.mock import MagicMock, patch
from google.genai.errors import ServerError

@pytest.fixture(autouse=True)
def mock_rag_initialization(monkeypatch):
    mock_components = {
        "qdrant_client": MagicMock()
    }

    monkeypatch.setattr(
        "app.main.initialize_rag_components",
        lambda: mock_components
    )

def test_home():
    with TestClient(app) as client:
        response = client.get("/")

    assert response.status_code == 200
    assert response.json() == {
        "message": "Kubernetes RAG API is running!"
    }


def test_health():
    with TestClient(app) as client:
        response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "healthy",
        "checks": {
            "rag_components": "healthy",
            "qdrant": "healthy"
        }
    }
def test_health_qdrant_unavailable():
    mock_components = {
        "qdrant_client": MagicMock()
    }

    mock_components["qdrant_client"].get_collections.side_effect = (
        Exception("Qdrant unavailable")
    )

    with patch(
        "app.main.initialize_rag_components",
        return_value=mock_components
    ):
        with TestClient(app) as client:
            response = client.get("/health")

    assert response.status_code == 503
    assert response.json() == {
        "detail": "Qdrant is unavailable"
    }


def test_ask_success():
    mock_components = {"qdrant_client": MagicMock()}
    mock_result = {
        "answer": "Check the image name and registry credentials.",
        "sources": [],
        "status": "answered"
    }

    with patch(
        "app.main.initialize_rag_components",
        return_value=mock_components
    ), patch(
        "app.main.get_rag_answer",
        return_value=mock_result
    ):
        with TestClient(app) as client:
            response = client.post(
                "/ask",
                json={"question": "How do I troubleshoot ImagePullBackOff?"}
            )

    assert response.status_code == 200
    assert response.json()["status"] == "answered"
    assert response.json()["answer"] == mock_result["answer"]


def test_ask_gemini_server_error():
    mock_components = {"qdrant_client": MagicMock()}

    with patch(
        "app.main.initialize_rag_components",
        return_value=mock_components
    ), patch(
        "app.main.get_rag_answer",
        side_effect=ServerError(
            503,
            {"error": {"message": "Service unavailable"}}
        )
    ):
        with TestClient(app) as client:
            response = client.post(
                "/ask",
                json={"question": "How do I troubleshoot ImagePullBackOff?"}
            )

    assert response.status_code == 503
    assert "temporarily unavailable" in response.json()["detail"]

def test_ask_unexpected_error():
    mock_components = {"qdrant_client": MagicMock()}

    with patch(
        "app.main.initialize_rag_components",
        return_value=mock_components
    ), patch(
        "app.main.get_rag_answer",
        side_effect=RuntimeError("Unexpected failure")
    ):
        with TestClient(app) as client:
            response = client.post(
                "/ask",
                json={"question": "How do I troubleshoot ImagePullBackOff?"}
            )

    assert response.status_code == 500
    assert response.json()["detail"] == (
        "Internal server error while processing the question"
    )


def test_ask_invalid_question():
    with TestClient(app) as client:
        response = client.post(
            "/ask",
            json={"question": "Hi"}
        )

    assert response.status_code == 422


def test_ask_missing_question():
    with TestClient(app) as client:
        response = client.post("/ask", json={})

    assert response.status_code == 422
