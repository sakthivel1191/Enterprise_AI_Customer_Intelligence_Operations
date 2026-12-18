
import os

os.environ["API_KEY"] = "test-api-key"
os.environ["DATABASE_URL"] = "sqlite+pysqlite:///:memory:"

import pytest

from fastapi.testclient import TestClient
from src.api.main import app


PROTECTED_REQUESTS = [
    ("POST", "/predict/ticket/category", {"json": {"ticket_text": "My payment failed"}}),
    ("POST", "/predict/ticket/priority", {"json": {"ticket_text": "My payment failed"}}),
    ("POST", "/predict/churn", {"json": {"customer_data": {"age": 25}}}),
    ("POST", "/search/", {"json": {"question": "What is the company policy?"}}),
    ("POST", "/chat/stream", {"json": {"message": "Hello", "session_id": "test-session"}}),
    ("POST", "/agent/run", {"json": {"message": "Show sales summary", "session_id": "test-session"}}),
    ("GET", "/history/test-session", {}),
    ("GET", "/agent/approvals/pending", {}),
    ("POST", "/agent/approve/test-action", {"json": {"approved": True}}),
    ("GET", "/agent/usage/test-session", {}),
    (
        "POST",
        "/documents/analyze",
        {
            "files": {
                "file": (
                    "resume.txt",
                    b"Python developer with two years of experience.",
                    "text/plain"
                )
            }
        }
    )
]


@pytest.fixture
def client():
    with TestClient(app) as test_client:
        yield test_client


@pytest.mark.parametrize("method,path,kwargs", PROTECTED_REQUESTS)
def test_protected_routes_reject_missing_api_key(client, method, path, kwargs):
    response = client.request(method, path, **kwargs)
    assert response.status_code == 401


@pytest.mark.parametrize("method,path,kwargs", PROTECTED_REQUESTS)
def test_protected_routes_reject_invalid_api_key(client, method, path, kwargs):
    response = client.request(
        method,
        path,
        headers={"x-api-key": "invalid-test-key"},
        **kwargs
    )
    assert response.status_code == 401


def test_home_route_is_public(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "message" in response.json()


def test_health_route_is_public(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert "status" in response.json()
    assert "database" in response.json()
