def test_models_returns_list(client):
    r = client.get("/v1/models")
    assert r.status_code == 200
    data = r.json()
    assert "data" in data
    ids = [m["id"] for m in data["data"]]
    assert "qwen2.5:3b" in ids