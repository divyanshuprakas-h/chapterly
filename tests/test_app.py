"""Automated tests for extraction, chunking, persistence, RAG gating, images, and API endpoints."""

import os
import tempfile
import pymupdf
import pytest
from fastapi.testclient import TestClient


def _make_sample_pdf(path: str, two_column: bool = True) -> None:
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    if two_column:
        # Left column
        page.insert_text((50, 60), "Reprint 2025-26", fontsize=9)
        page.insert_text((50, 90), "11.1 Production of Sound", fontsize=12)
        page.insert_text(
            (50, 115),
            "Sound is produced by vibrating objects.\n"
            "When a school bell is struck with a hammer,\n"
            "the bell vibrates and produces sound waves.\n"
            "A stretched rubber band plucked by a finger\n"
            "also vibrates to and fro to produce sound.\n"
            "Human voice is produced by vocal cords.",
            fontsize=10,
        )
        # Right column
        page.insert_text((320, 90), "11.2 Propagation of Sound", fontsize=12)
        page.insert_text(
            (320, 115),
            "Sound needs a medium to travel.\n"
            "Sound cannot travel through a vacuum.\n"
            "When a tuning fork vibrates in air,\n"
            "it creates regions of compression and rarefaction.\n"
            "Compression is a region of high pressure.\n"
            "Rarefaction is a region of low pressure.\n"
            "The speed of sound in air is 331 m/s at 0 C.",
            fontsize=10,
        )
    else:
        page.insert_text((50, 60), "Hi", fontsize=10)
    doc.save(path)
    doc.close()


@pytest.fixture(autouse=True)
def _env_setup(tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_MODELS", "1")
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    import app.config as C
    import app.store as store

    C.FAKE_MODELS = True
    C.MIN_SIM = 0.45
    C.DATA_DIR = str(tmp_path / "data")
    store._cache.clear()
    yield


def test_extract_two_column_and_noise():
    from app.extract import extract_pages

    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as f:
        pdf_path = f.name
    try:
        _make_sample_pdf(pdf_path, two_column=True)
        pages = extract_pages(pdf_path)
        assert len(pages) == 1
        text = pages[0]["text"]
        assert "Reprint 2025-26" not in text
        # Left column appears before right column
        assert text.index("11.1 Production of Sound") < text.index("11.2 Propagation of Sound")
    finally:
        os.unlink(pdf_path)


def test_extract_scanned_pdf_raises():
    from app.extract import extract_pages

    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as f:
        pdf_path = f.name
    try:
        _make_sample_pdf(pdf_path, two_column=False)
        with pytest.raises(ValueError, match="No extractable text"):
            extract_pages(pdf_path)
    finally:
        os.unlink(pdf_path)


def test_chunker_metadata_and_overlap():
    from app.chunker import chunk_pages

    pages = [
        {
            "page": 1,
            "text": "11.1 Production of Sound\n"
            + " ".join(f"Sentence number {i} explains vibration." for i in range(40)),
        }
    ]
    chunks = chunk_pages(pages, target_words=80, overlap_words=20)
    assert len(chunks) >= 2
    assert chunks[0]["section"] == "11.1 Production of Sound"
    assert chunks[0]["pages"] == [1]
    # Overlap means end of chunk 0 appears at start of chunk 1
    assert any(w in chunks[1]["text"] for w in chunks[0]["text"].split()[-10:])


def test_store_path_traversal_and_reload():
    import numpy as np
    from app import store

    with pytest.raises(ValueError, match="bad topicId"):
        store.load("../../etc")

    chunks = [{"id": "c000", "text": "hello", "pages": [1], "section": "Intro"}]
    vecs = np.ones((1, 4), dtype="float32")
    store.save("abc123", chunks, vecs)
    store._cache.clear()  # simulate server restart
    loaded = store.load("abc123")
    assert loaded is not None
    assert loaded[0][0]["text"] == "hello"


def test_api_upload_chat_and_edge_cases(tmp_path):
    from app.main import app

    client = TestClient(app)

    # Home page
    r = client.get("/")
    assert r.status_code == 200

    # Upload .txt renamed to .pdf -> 400 magic bytes check
    r = client.post(
        "/upload",
        files={"file": ("fake.pdf", b"not a real pdf content", "application/pdf")},
    )
    assert r.status_code == 400
    assert "not a real PDF" in r.json()["detail"]

    # Upload non-pdf extension -> 400
    r = client.post(
        "/upload",
        files={"file": ("notes.txt", b"%PDF-1.4 ...", "text/plain")},
    )
    assert r.status_code == 400

    # Upload scanned/empty PDF -> 422
    scanned_path = tmp_path / "scanned.pdf"
    _make_sample_pdf(str(scanned_path), two_column=False)
    r = client.post(
        "/upload",
        files={"file": ("scanned.pdf", scanned_path.read_bytes(), "application/pdf")},
    )
    assert r.status_code == 422

    # Upload oversized PDF -> 413
    import app.config as C

    orig_max = C.MAX_PDF_MB
    C.MAX_PDF_MB = 0
    try:
        r = client.post(
            "/upload",
            files={"file": ("big.pdf", b"%PDF-1.4 data", "application/pdf")},
        )
        assert r.status_code == 413
    finally:
        C.MAX_PDF_MB = orig_max

    # Chat before upload -> 404
    r = client.post("/chat", json={"topicId": "nonexistent1", "question": "What is sound?"})
    assert r.status_code == 404

    # Chat invalid topicId -> 400
    r = client.post("/chat", json={"topicId": "../../etc", "question": "What is sound?"})
    assert r.status_code == 400

    # Valid upload
    valid_path = tmp_path / "sound.pdf"
    _make_sample_pdf(str(valid_path), two_column=True)
    r = client.post(
        "/upload",
        files={"file": ("sound.pdf", valid_path.read_bytes(), "application/pdf")},
    )
    assert r.status_code == 200
    data = r.json()
    topic_id = data["topicId"]
    assert data["pages"] == 1
    assert data["chunks"] >= 1

    # Empty / whitespace / 5000-char question -> 422
    for bad_q in ["", "   ", "a" * 5001]:
        r = client.post("/chat", json={"topicId": topic_id, "question": bad_q})
        assert r.status_code == 422

    # Out-of-scope question -> refusal, no image
    r = client.post(
        "/chat",
        json={"topicId": topic_id, "question": "Who won the cricket world cup?"},
    )
    assert r.status_code == 200
    body = r.json()
    assert "couldn't find" in body["answer"].lower()
    assert body["image"] is None

    # In-scope question -> grounded answer
    r = client.post(
        "/chat",
        json={"topicId": topic_id, "question": "How is sound produced by a vibrating bell?"},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["sources"]

    # GET /images/{topicId}
    assert client.get(f"/images/{topic_id}").status_code == 200
    assert client.get("/images/bad-id!").status_code == 400
    assert client.get("/images/unknown123").status_code == 404


def test_ollama_unavailable_returns_503(tmp_path):
    import app.config as C
    from app.main import app

    client = TestClient(app)
    valid_path = tmp_path / "sound.pdf"
    _make_sample_pdf(str(valid_path), two_column=True)

    C.FAKE_MODELS = False
    C.OLLAMA_URL = "http://127.0.0.1:59999"  # closed port
    r = client.post(
        "/upload",
        files={"file": ("sound.pdf", valid_path.read_bytes(), "application/pdf")},
    )
    assert r.status_code == 503
