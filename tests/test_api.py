"""API integration tests for the Intelligent Phishing URL Classifier."""

from __future__ import annotations

from fastapi.testclient import TestClient


def test_health_endpoint(client: TestClient) -> None:
    """GET /health should return a healthy status payload."""
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "healthy"}


def test_valid_url_prediction(client: TestClient) -> None:
    """POST /predict should classify a valid URL and return the API contract."""
    response = client.post("/predict", json={"url": "https://example.com"})
    assert response.status_code == 200
    payload = response.json()
    assert set(payload.keys()) == {"url", "prediction", "risk_score", "probability"}
    assert payload["url"] == "https://example.com"
    assert payload["prediction"] in {"phishing", "legitimate"}


def test_invalid_url_format(client: TestClient) -> None:
    """POST /predict should reject payloads where url is not a string."""
    response = client.post("/predict", json={"url": 12345})
    assert response.status_code == 422
    assert "detail" in response.json()


def test_empty_url(client: TestClient) -> None:
    """POST /predict should reject an empty url value."""
    response = client.post("/predict", json={"url": ""})
    assert response.status_code == 422


def test_missing_url_field(client: TestClient) -> None:
    """POST /predict should reject requests without the url field."""
    response = client.post("/predict", json={})
    assert response.status_code == 422


def test_predict_text_endpoint(client: TestClient) -> None:
    """POST /predict/text should analyze text and extract URLs."""
    response = client.post(
        "/predict/text",
        json={
            "text": (
                "URGENT: Verify your account immediately at "
                "http://secure-login-verify.example.com/account/update"
            )
        },
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["input_type"] == "text"
    assert payload["prediction"] in {"phishing", "legitimate"}
    assert len(payload["extracted_urls"]) >= 1
    assert payload["text_risk_score"] > 0


def test_predict_email_endpoint(client: TestClient) -> None:
    """POST /predict/email should parse HTML email content."""
    html_email = """
    <html><body>
      <p>Your PayPal account has been suspended.</p>
      <a href="http://secure-login-verify.example.com/account/update">Click here</a>
    </body></html>
    """
    response = client.post("/predict/email", json={"text": html_email})
    assert response.status_code == 200
    payload = response.json()
    assert payload["input_type"] == "email"
    assert len(payload["extracted_urls"]) >= 1
