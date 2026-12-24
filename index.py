"""Stateless FastAPI entry point for Vercel. The browser keeps the chapter index."""
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
import json

from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
import pymupdf

from app import chunker, extract, local

app = FastAPI(title="Chapterly")
app.mount("/static", StaticFiles(directory="static"), name="static")
IMAGES = json.loads(Path("data/images.json").read_text())


@app.get("/")
def home():
    html = Path("static/index.html").read_text()
    return HTMLResponse(html.replace("20 MB", "4 MB · Processed on the server. Avoid sensitive documents.")
                       .replace("Private study space", "Study space"))


@app.get("/chapter/sample")
def original():
    return FileResponse("Sound.pdf", media_type="application/pdf")


def prepare(path, sample):
    try:
        with pymupdf.open(path) as doc:
            if doc.page_count > 150 or doc.needs_pass:
                raise ValueError("Use an unlocked PDF of up to 150 pages.")
        pages = extract.extract_pages(str(path))
    except (RuntimeError, ValueError, pymupdf.FileDataError) as exc:
        raise HTTPException(422, "Use an unlocked text PDF of up to 150 pages.") from exc
    chunks = chunker.chunk_pages(pages)
    if not chunks or len(chunks) > 1200 or len(json.dumps(chunks)) > 3000000:
        raise HTTPException(422, "Choose a shorter chapter with selectable text.")
    return dict(topicId="sample" if sample else "upload", pages=len(pages),
                sample=sample, images=len(IMAGES) if sample else 0, mode="Chapter search",
                chunks=len(chunks), passages=[] if sample else chunks, index=chunks if sample else [])


@lru_cache(maxsize=1)
def sample_index():
    return prepare(Path("Sound.pdf"), True)


@app.post("/sample")
def sample():
    return {k: v for k, v in sample_index().items() if k != "index"}


@app.post("/upload")
def upload(file: UploadFile):
    data = file.file.read(4000001)
    if len(data) > 4000000 or not data.startswith(b"%PDF"):
        raise HTTPException(422, "Choose a PDF up to 4 MB.")
    if data == Path("Sound.pdf").read_bytes():
        return sample()
    with TemporaryDirectory() as folder:
        path = Path(folder) / "chapter.pdf"
        path.write_bytes(data)
        return prepare(path, False)


class Passage(BaseModel):
    id: str = Field(max_length=20)
    text: str = Field(max_length=30000)
    section: str = Field(max_length=120)
    pages: list[int] = Field(min_length=1, max_length=1)


class Chat(BaseModel):
    question: str = Field(min_length=2, max_length=500)
    topicId: str
    passages: list[Passage] = Field(default_factory=list, max_length=1200)


@app.post("/chat")
def chat(body: Chat):
    if body.topicId == "sample":
        return local.search(body.question, sample_index()["index"], IMAGES)
    if not body.passages:
        raise HTTPException(422, "Open a chapter first.")
    return local.search(body.question, [p.model_dump() for p in body.passages], [])
