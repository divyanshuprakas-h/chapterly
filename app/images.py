"""Image metadata loading, embedding index, and single-best-image selection."""

import json
import logging
import os
import numpy as np
from . import config as C, llm

logger = logging.getLogger(__name__)


def load_images(path: str = "data/images.json", strict: bool = False) -> list[dict]:
    """Load diagram metadata. Skips missing files with a warning unless strict=True."""
    if not os.path.exists(path):
        if strict:
            raise FileNotFoundError(f"Missing image metadata file: {path}")
        logger.warning("Image metadata file %s not found; image retrieval disabled.", path)
        return []
    with open(path, "r", encoding="utf-8") as f:
        items = json.load(f)
    available = []
    for it in items:
        img_path = os.path.join("static/images", it["filename"])
        if not os.path.exists(img_path):
            if strict:
                raise AssertionError(f"missing {it['filename']}")
            logger.warning("Diagram image missing at %s; skipping.", img_path)
            continue
        available.append(it)
    return available


def image_text(it: dict) -> str:
    """Text embedded for each diagram: title + keywords + description."""
    return f"search_document: {it['title']}. {', '.join(it['keywords'])}. {it['description']}"


def build_image_index(items: list[dict]) -> np.ndarray | None:
    """Embed all diagram descriptions once."""
    if not items:
        return None
    return llm.embed([image_text(i) for i in items])


def pick_image(
    query: str,
    answer_text: str,
    items: list[dict],
    img_vecs: np.ndarray | None,
    grounded: bool = True,
) -> dict | None:
    """ONE best image or None. Score = 0.6*sim(query) + 0.4*sim(answer) + keyword bonus."""
    if not grounded or not items or img_vecs is None or len(img_vecs) == 0:
        return None
    qv = llm.embed(["search_query: " + query, "search_query: " + answer_text[:500]])
    s = 0.6 * (img_vecs @ qv[0]) + 0.4 * (img_vecs @ qv[1])
    ql = (query + " " + answer_text).lower()
    for j, it in enumerate(items):
        s[j] += 0.03 * sum(k.lower() in ql for k in it["keywords"])  # tie-breaker only
    j = int(np.argmax(s))
    if s[j] < C.IMG_MIN_SIM:
        return None
    return {
        **items[j],
        "url": items[j].get("url") or f"/static/images/{items[j]['filename']}",
        "score": round(float(s[j]), 3),
    }
