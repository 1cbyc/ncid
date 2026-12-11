import pytest
from fastapi.testclient import TestClient

from ncid.app import create_app


class FakePredictor:
    def __init__(self):
        self.selection = {"selected": "test"}

    def predict(self, text):
        return {"prediction": "price_enquiry", "status": "uncertain"}


@pytest.fixture
def client():
    with TestClient(create_app(FakePredictor())) as session:
        yield session


def test_valid_message_and_security_headers(client):
    response = client.post("/api/predict", json={"text": "How much?"})
    assert response.status_code == 200
    assert response.json()["status"] == "uncertain"
    assert response.headers["cache-control"] == "no-store"
    assert "script-src 'self'" in response.headers["content-security-policy"]


@pytest.mark.parametrize("payload", [{"text": " "}, {"text": "a" * 501}, {"text": 42},
                                     {"text": "x", "secret": True}, {}])
def test_invalid_messages(client, payload):
    assert client.post("/api/predict", json=payload).status_code == 422


def test_oversized_body_and_invalid_json(client):
    assert client.post("/api/predict", content=b"x" * 9000).status_code == 413
    assert client.post("/api/predict", content=b"{broken").status_code == 422


def test_home_and_health(client):
    assert client.get("/health").json()["status"] == "ok"
    assert "No human review yet" in " ".join(client.get("/").text.split())
    assert client.get("/static/style.css").status_code == 200
    page = client.get("/").text
    assert 'href="https://nsisong.com"' in page
    assert 'href="https://nsisonglabs.com"' in page
