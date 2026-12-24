"""FastAPI endpoints for PDF ingestion, grounded Q&A, and diagram listing."""

import os
import shutil
from pathlib import Path
from . import local
import uuid
import numpy as np
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, field_validator
from . import config as C, extract, chunker, llm, store, rag, images

app = FastAPI(title="Chapterly")
app.mount("/static", StaticFiles(directory="static"), name="static")

IMAGES = images.load_images()
IMG_VECS = None  # built lazily on first use so the server starts even if Ollama is slow


@app.get("/")
def home():
    return FileResponse("static/index.html")


@app.post("/sample")
def sample():
    return index_pdf(Path("Sound.pdf").read_bytes())


@app.post("/upload")
def upload(file: UploadFile = File(...)):
    if not (file.filename or "").lower().endswith(".pdf"):
        raise HTTPException(400, "Only .pdf files are accepted")
    return index_pdf(file.file.read(C.MAX_PDF_MB * 1024 * 1024 + 1))


def index_pdf(data):
    if len(data) > C.MAX_PDF_MB * 1024 * 1024:
        raise HTTPException(413, f"PDF larger than {C.MAX_PDF_MB} MB")
    if not data.startswith(b"%PDF"):
        raise HTTPException(400, "File is not a real PDF")
    sound = data == Path("Sound.pdf").read_bytes()
    vector = C.USE_OLLAMA or C.FAKE_MODELS
    topic_id = ("v" if vector else "l") + ("s" if sound else "u") + uuid.uuid4().hex
    folder = Path(store.tdir(topic_id))
    folder.mkdir(parents=True)
    try:
        return build_index(data, folder, topic_id, sound, vector)
    except Exception:
        shutil.rmtree(folder, ignore_errors=True)
        raise


def build_index(data, folder, topic_id, sound, vector):
    path = folder / "chapter.pdf"
    path.write_bytes(data)
    try:
        pages = extract.extract_pages(str(path))
        topic_imgs = [] if sound else extract.extract_images(
            str(path), str(folder / "images"), topic_id
        )
    except (ValueError, RuntimeError) as e:
        raise HTTPException(422, str(e)) from e

    chunks = chunker.chunk_pages(pages)
    if not chunks:
        raise HTTPException(422, "No usable text found")

    result = dict(topicId=topic_id, pages=len(pages), chunks=len(chunks),
                  images=len(IMAGES if sound else topic_imgs), sample=sound,
                  mode="Ollama" if vector else "Local search")
    if not vector:
        store.save(topic_id, chunks, np.empty((len(chunks), 0)))
        if topic_imgs:
            store.save_topic_images(topic_id, topic_imgs, np.empty((len(topic_imgs), 0)))
        return result
    vecs = []
    try:
        for i in range(0, len(chunks), 16):  # batch to stay inside model limits
            vecs.append(
                llm.embed(["search_document: " + c["text"] for c in chunks[i : i + 16]])
            )
        if topic_imgs:
            topic_img_vecs = images.build_image_index(topic_imgs)
            if topic_img_vecs is not None:
                store.save_topic_images(topic_id, topic_imgs, topic_img_vecs)
    except llm.LLMUnavailableError as e:
        raise HTTPException(503, str(e)) from e

    store.save(topic_id, chunks, np.vstack(vecs))
    return result


@app.get("/chapter/{topic_id}")
def chapter(topic_id: str):
    if not topic_id.isalnum():
        raise HTTPException(400, "Invalid topicId")
    path = Path(store.tdir(topic_id)) / "chapter.pdf"
    if not path.is_file():
        raise HTTPException(404, "Unknown chapter")
    return FileResponse(path, media_type="application/pdf")


class ChatIn(BaseModel):
    topicId: str
    question: str = Field(min_length=2, max_length=500)

    @field_validator("question")
    @classmethod
    def question_not_blank(cls, v: str) -> str:
        stripped = v.strip()
        if len(stripped) < 2:
            raise ValueError("Question must contain at least 2 non-whitespace characters")
        return stripped


@app.post("/chat")
def chat(body: ChatIn):
    global IMG_VECS
    try:
        t = store.load(body.topicId)
    except ValueError as e:
        raise HTTPException(400, "Invalid topicId") from e
    if t is None:
        raise HTTPException(404, "Unknown topicId - upload a PDF first")

    chunks, vecs = t
    q = body.question
    sound = body.topicId.startswith(("vs", "ls"))
    if not vecs.shape[1]:
        saved = store.load_topic_images(body.topicId)
        return local.search(q, chunks, IMAGES if sound else saved[0] if saved else [])
    try:
        res = rag.answer(q, chunks, vecs)
        if sound and IMAGES and IMG_VECS is None:
            IMG_VECS = images.build_image_index(IMAGES)

        all_items = list(IMAGES) if sound else []
        vec_parts = [IMG_VECS] if sound and IMG_VECS is not None else []
        topic_img_data = store.load_topic_images(body.topicId)
        if topic_img_data is not None:
            t_items, t_vecs = topic_img_data
            all_items.extend(t_items)
            vec_parts.append(t_vecs)

        all_vecs = np.vstack(vec_parts) if vec_parts else None
        img = images.pick_image(
            q, res["answer"], all_items, all_vecs, grounded=res["grounded"]
        )
    except llm.LLMUnavailableError as e:
        raise HTTPException(503, str(e)) from e

    return {
        "answer": res["answer"],
        "image": img,
        "sources": res["sources"],
        "debug": {"top_score": round(res["top_score"], 3)},
    }


@app.get("/topic-images/{topic_id}/{filename}")
def get_topic_image(topic_id: str, filename: str):
    try:
        d = store.tdir(topic_id)
    except ValueError as e:
        raise HTTPException(400, "Invalid topicId") from e
    safe_name = os.path.basename(filename)
    if safe_name != filename:
        raise HTTPException(400, "Invalid filename")
    img_path = os.path.join(d, "images", safe_name)
    if not os.path.isfile(img_path):
        raise HTTPException(404, "Image not found")
    return FileResponse(img_path)


@app.get("/images/{topic_id}")
def list_images(topic_id: str):
    try:
        t = store.load(topic_id)
    except ValueError as e:
        raise HTTPException(400, "Invalid topicId") from e
    if t is None:
        raise HTTPException(404, "Unknown topicId")
    out = [{**i, "url": f"/static/images/{i['filename']}"} for i in IMAGES if topic_id.startswith(("vs", "ls"))]
    topic_img_data = store.load_topic_images(topic_id)
    if topic_img_data is not None:
        out.extend(topic_img_data[0])
    return out
