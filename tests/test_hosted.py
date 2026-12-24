from fastapi.testclient import TestClient
import pymupdf
from index import app, sample_index


def test_hosted():
    client = TestClient(app)
    assert client.get("/").status_code == 200
    sample = client.post("/sample").json()
    sample_index.cache_clear()
    answer = client.post("/chat", json=dict(topicId=sample["topicId"], question="When do we hear a distinct echo?")).json()
    assert "0.1s" in answer["answer"]
    assert client.get(answer["image"]["url"]).status_code == 200
    with pymupdf.open() as pdf:
        pdf.new_page().insert_textbox((50, 50, 480, 700), "Bees visit flowers to collect pollen and nectar. " * 8)
        data = client.post("/upload", files={"file": ("notes.pdf", pdf.tobytes())}).json()
    reply = client.post("/chat", json=dict(topicId=data["topicId"], passages=data["passages"], question="What do bees collect?"))
    assert "nectar" in reply.json()["answer"]
