def test_eval_run_returns_results(client):
    r = client.post("/v1/eval/run", json={"models": ["qwen2.5:3b"]})
    assert r.status_code == 200

    body = r.json()
    assert "results" in body
    assert "qwen2.5:3b" in body["results"]
    # есть оценки
    assert "scores" in body["results"]["qwen2.5:3b"]