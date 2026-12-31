"""HTTP-level tests: the real FastAPI app against a real trained model."""

from __future__ import annotations

import pytest


def test_health_reports_a_loaded_model(client) -> None:
    response = client.get("/health")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["model_version"]


def test_health_is_503_when_the_model_is_missing(client) -> None:
    from app.main import app

    saved = app.state.model
    app.state.model = None
    try:
        response = client.get("/health")

        # The status code is what a container check reads, so it has to carry the news.
        assert response.status_code == 503
        body = response.json()
        assert body["status"] == "degraded"
        assert body["model_loaded"] is False
    finally:
        app.state.model = saved


def test_liveness_stays_200_without_a_model(client) -> None:
    from app.main import app

    saved = app.state.model
    app.state.model = None
    try:
        response = client.get("/live")

        assert response.status_code == 200
        assert response.json()["status"] == "alive"
    finally:
        app.state.model = saved


def test_classify_routes_a_clear_billing_ticket(client) -> None:
    response = client.post("/classify", json={"text": "I was charged twice for the same order"})

    assert response.status_code == 200
    body = response.json()
    assert body["category"] == "billing"
    assert body["confidence"] > 0.45
    assert body["needs_human_review"] is False
    assert len(body["alternatives"]) == 2
    assert body["alternatives"][0]["confidence"] <= body["confidence"]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("where is my parcel", "shipping"),
        ("the app keeps crashing when I open the cart", "technical"),
        ("how do I change my email address", "account"),
        ("I want a refund for order 9921", "refund"),
    ],
)
def test_clear_tickets_are_auto_routed(client, text: str, expected: str) -> None:
    body = client.post("/classify", json={"text": text}).json()

    assert body["category"] == expected
    assert body["needs_human_review"] is False


def test_a_vague_ticket_is_escalated_to_a_human(client) -> None:
    body = client.post("/classify", json={"text": "hello"}).json()

    assert body["needs_human_review"] is True


def test_threshold_can_be_overridden_per_request(client) -> None:
    body = client.post("/classify", json={"text": "where is my parcel", "threshold": 1.0}).json()

    assert body["needs_human_review"] is True


def test_text_shorter_than_three_characters_is_rejected(client) -> None:
    response = client.post("/classify", json={"text": "hi"})

    assert response.status_code == 422


def test_batch_preserves_ids_and_counts_reviews(client) -> None:
    response = client.post(
        "/classify/batch",
        json={
            "items": [
                {"id": "t-1", "text": "where is my parcel"},
                {"id": "t-2", "text": "I want a refund for order 9921"},
                {"id": "t-3", "text": "hello"},
            ]
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert [item["id"] for item in body["results"]] == ["t-1", "t-2", "t-3"]
    assert body["needs_human_review"] == 1


def test_empty_batch_is_rejected(client) -> None:
    assert client.post("/classify/batch", json={"items": []}).status_code == 422


def test_model_endpoint_exposes_categories_and_metrics(client) -> None:
    body = client.get("/model").json()

    assert sorted(body["categories"]) == ["account", "billing", "refund", "shipping", "technical"]
    assert body["metrics"]["macro_f1"] > 0.6
    assert body["confidence_threshold"] == pytest.approx(0.45)


def test_whitespace_only_text_is_rejected(client) -> None:
    response = client.post("/classify", json={"text": "   "})

    assert response.status_code == 422
