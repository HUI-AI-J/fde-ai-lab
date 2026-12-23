from fastapi.testclient import TestClient
from app.main import app


def test_documents_structure():
    client = TestClient(app)
    resp = client.get("/documents")
    assert resp.status_code == 200

    data = resp.json()
    assert "documents" in data
    assert isinstance(data["documents"], list)
    assert len(data["documents"]) >= 1

    doc = data["documents"][0]
    assert "name" in doc
    assert "chunks" in doc
    assert "status" in doc