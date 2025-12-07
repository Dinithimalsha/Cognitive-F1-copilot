import pytest
from fastapi.testclient import TestClient
from src.api.server import app

client = TestClient(app)

def test_race_engineer_chat():
    """Verify that the Race Engineer endpoint returns a valid response."""
    response = client.post("/api/engineer/chat", json={"message": "How are the tires?"})
    assert response.status_code == 200
    data = response.json()
    assert "reply" in data
    assert isinstance(data["reply"], str)
    assert len(data["reply"]) > 0
    print(f"Engineer Reply: {data['reply']}")

def test_race_engineer_context_awareness():
    """Verify that the Engineer responds differently based on keywords (Mock logic)."""
    # Test Tire query
    resp_tire = client.post("/api/engineer/chat", json={"message": "Tire status"})
    assert "tire" in resp_tire.json()["reply"].lower() or "degradation" in resp_tire.json()["reply"].lower()
    
    # Test Pit query
    resp_pit = client.post("/api/engineer/chat", json={"message": "When should I pit?"})
    assert "box" in resp_pit.json()["reply"].lower() or "window" in resp_pit.json()["reply"].lower()
