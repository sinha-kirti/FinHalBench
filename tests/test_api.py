from __future__ import annotations

import importlib

from fastapi.testclient import TestClient


def test_api_health_and_run_creation(tmp_path, monkeypatch):
    db_path = tmp_path / "finhalb.db"
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db_path}")

    import finhalb.src.storage.db as db_module

    importlib.reload(db_module)
    import finhalb.src.api.app as api_module

    importlib.reload(api_module)

    client = TestClient(api_module.app)

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    response = client.post(
        "/runs",
        json={
            "output_dir": str(tmp_path / "runs"),
            "top_k": 2,
            "model_families": ["chatgpt", "llama"],
            "temperature": 0.2,
        },
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["run_ids"]
    assert payload["result"]["comparison"]
