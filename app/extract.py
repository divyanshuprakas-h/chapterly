"""PDF -> clean text pages and embedded figures (handles 2-column layout, watermarks, headers/footers)."""

import os
import re
import pymupdf  # pip install pymupdf

NOISE = re.compile(r"^(Reprint \d{4}-\d{2}|SCIENCE|SOUND|OUND|\d{1,3})$", re.I)


def _dedupe_lines(text: str) -> str:
    """Bold text in this PDF is printed 5x ('Fig. 11.7:' repeated). Collapse repeats."""
    out = []
    for ln in (l.strip() for l in text.splitlines()):
        if not ln or NOISE.match(ln):
            continue
        if out and ln == out[-1]:
            continue
        out.append(ln)
    return "\n".join(out)


def extract_pages(pdf_path: str) -> list[dict]:
    """Return list of {"page": int, "text": str}. Raises ValueError for unreadable/scanned PDFs."""
    try:
        doc = pymupdf.open(pdf_path)
    except Exception as e:
        raise ValueError(f"Not a valid PDF: {e}") from e

    with doc:
        if doc.page_count == 0:
            raise ValueError("PDF has no pages")
        pages = []
        for i, page in enumerate(doc, start=1):
            mid = page.rect.width / 2
            blocks = [b for b in page.get_text("blocks") if b[6] == 0]

            # reading order: left column top->bottom, then right column top->bottom
            # (a block that starts in the left half and is wide, e.g. a title, counts as left)
            def key(b):
                col = 0 if b[0] < mid - 20 else 1
                return (col, round(b[1]), b[0])

            blocks.sort(key=key)
            text = "\n".join(b[4] for b in blocks)
            text = _dedupe_lines(text)
            if text:
                pages.append({"page": i, "text": text})

    total_chars = sum(len(p["text"]) for p in pages)
    if total_chars < 200:
        raise ValueError("No extractable text (scanned PDF?). OCR is not supported.")
    return pages


def extract_images(pdf_path: str, out_dir: str, topic_id: str) -> list[dict]:
    """Extract embedded content images (filtering watermarks/tiny icons) with nearby caption text."""
    os.makedirs(out_dir, exist_ok=True)
    items: list[dict] = []
    seen_xrefs: set[int] = set()

    with pymupdf.open(pdf_path) as doc:
        for pno, page in enumerate(doc, start=1):
            pw, ph = page.rect.width, page.rect.height
            text_blocks = [b for b in page.get_text("blocks") if b[6] == 0]
            for im in page.get_image_info(xrefs=True):
                xref = im.get("xref", 0)
                if not xref or xref in seen_xrefs:
                    continue
                x0, y0, x1, y1 = im["bbox"]
                bw, bh = x1 - x0, y1 - y0
                # Filter out full-page scans/watermarks and tiny decorative icons
                if bw < 40 or bh < 40 or bw > pw * 0.65 or bh > ph * 0.55:
                    continue
                # Skip top-right header QR code on page 1
                if pno == 1 and x0 > pw * 0.7 and y0 < 120:
                    continue

                near_rect = pymupdf.Rect(x0 - 40, y0 - 40, x1 + 180, y1 + 180)
                near_text = "\n".join(
                    b[4] for b in text_blocks if pymupdf.Rect(b[:4]).intersects(near_rect)
                )
                desc = _dedupe_lines(near_text).replace("\n", " ").strip()[:400]
                if len(desc) < 25:
                    continue

                try:
                    info = doc.extract_image(xref)
                    ext = info.get("ext", "png")
                    raw = info["image"]
                except Exception:
                    continue

                seen_xrefs.add(xref)
                fname = f"pdf_p{pno}_{xref}.{ext}"
                with open(os.path.join(out_dir, fname), "wb") as f:
                    f.write(raw)

                # Use first ~6 words of nearby text as a concise title
                words = desc.split()
                short_title = " ".join(words[:6]) + ("..." if len(words) > 6 else "")
                items.append(
                    {
                        "id": f"pdf_p{pno}_{xref}",
                        "filename": fname,
                        "title": f"{short_title} (p. {pno})",
                        "keywords": [],
                        "description": desc,
                        "url": f"/topic-images/{topic_id}/{fname}",
                    }
                )
    return items
