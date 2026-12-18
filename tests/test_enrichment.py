
from src.ingestion import enrichment


class MockResponse:

    def raise_for_status(self):
        pass

    def json(self):
        return [
            {
                "id": 1,
                "name": "Test Customer",
                "email": "test@example.com",
                "company": {
                    "name": "Test Company"
                }
            }
        ]


def test_customer_enrichment(monkeypatch):
    def mock_get(*args, **kwargs):
        return MockResponse()

    monkeypatch.setattr(
        enrichment.requests,
        "get",
        mock_get
    )

    customers = enrichment.fetch_customer_enrichment()

    assert isinstance(customers, list)
    assert len(customers) == 1
    assert customers[0]["name"] == "Test Customer"
    assert customers[0]["email"] == "test@example.com"


def test_empty_customer_enrichment(monkeypatch):
    class EmptyResponse:

        def raise_for_status(self):
            pass

        def json(self):
            return []

    monkeypatch.setattr(
        enrichment.requests,
        "get",
        lambda *args, **kwargs: EmptyResponse()
    )

    customers = enrichment.fetch_customer_enrichment()

    assert customers == []
