"""Per-topic persistence: data/<topicId>/{chunks.json, vectors.npy}"""

import json
import os
import numpy as np
from . import config as C

_cache: dict[str, tuple[list[dict], np.ndarray]] = {}


def tdir(topic_id: str) -> str:
    """Validate topicId and return its directory path."""
    if not topic_id.isalnum():  # blocks path traversal like ../../etc
        raise ValueError("bad topicId")
    return os.path.join(C.DATA_DIR, topic_id)


def save(topic_id: str, chunks: list[dict], vectors: np.ndarray) -> None:
    """Persist chunks and embedding vectors for a topic."""
    d = tdir(topic_id)
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "chunks.json"), "w", encoding="utf-8") as f:
        json.dump(chunks, f)
    np.save(os.path.join(d, "vectors.npy"), vectors)
    _cache[topic_id] = (chunks, vectors)


def load(topic_id: str) -> tuple[list[dict], np.ndarray] | None:
    """Load chunks and embedding vectors for a topic, or None if unknown."""
    if topic_id in _cache:
        return _cache[topic_id]
    d = tdir(topic_id)
    chunks_path = os.path.join(d, "chunks.json")
    vecs_path = os.path.join(d, "vectors.npy")
    if not os.path.exists(chunks_path) or not os.path.exists(vecs_path):
        return None
    with open(chunks_path, "r", encoding="utf-8") as f:
        chunks = json.load(f)
    obj = (chunks, np.load(vecs_path))
    _cache[topic_id] = obj
    return obj


_img_cache: dict[str, tuple[list[dict], np.ndarray]] = {}


def save_topic_images(topic_id: str, items: list[dict], vectors: np.ndarray) -> None:
    """Persist extracted PDF image metadata and embeddings for a topic."""
    d = tdir(topic_id)
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "topic_images.json"), "w", encoding="utf-8") as f:
        json.dump(items, f)
    np.save(os.path.join(d, "topic_image_vectors.npy"), vectors)
    _img_cache[topic_id] = (items, vectors)


def load_topic_images(topic_id: str) -> tuple[list[dict], np.ndarray] | None:
    """Load extracted PDF image metadata and embeddings for a topic, or None."""
    if topic_id in _img_cache:
        return _img_cache[topic_id]
    d = tdir(topic_id)
    meta_path = os.path.join(d, "topic_images.json")
    vecs_path = os.path.join(d, "topic_image_vectors.npy")
    if not os.path.exists(meta_path) or not os.path.exists(vecs_path):
        return None
    with open(meta_path, "r", encoding="utf-8") as f:
        items = json.load(f)
    obj = (items, np.load(vecs_path))
    _img_cache[topic_id] = obj
    return obj
