"""Extractive search. Rank passages by inverse document frequency and query coverage."""
import math
import re
from collections import Counter

STOP = set("""the what are when where does did how why which can and that for from with
this explain about tell could would should have has through into who will our you
give some there their they its describe chapter happens happen""".split())


def terms(text):
    return {w.removesuffix("s") for w in re.findall(r"[a-z0-9]{3,}", text.lower())
            if w not in STOP}


def search(question, chunks, diagrams):
    query = terms(question)
    docs = [terms(c["text"] + " " + c["section"]) for c in chunks]
    freq = Counter(w for doc in docs for w in doc)
    weights = {w: math.log(1 + len(docs)/(1 + freq[w])) for w in query}

    def rank(words):
        return sum(weights[w] for w in query & words) / (sum(weights.values()) or 1)

    definition = re.match(r"what (?:is|are) (?:an? |the )?([\w -]+)", question, re.I)
    pattern = None
    if definition:
        name = re.escape(definition[1].strip())
        pattern = re.compile(rf"\b(?:is (?:called )?(?:the |an? )?{name}\b|{name} (?:is|are) )", re.I)

    def bonus(text):
        return 0.25 if pattern and pattern.search(text) else 0

    hits = sorted(((rank(words), i) for i, words in enumerate(docs)),
                  key=lambda hit: hit[0] + bonus(chunks[hit[1]]["text"]), reverse=True)
    sources = []
    for score, i in hits:
        if len(sources) == 3:
            break
        if score < 0.48:
            continue
        c = chunks[i]
        sources.append(dict(chunk=c["id"], pages=c["pages"], text=c["text"], score=round(score, 3)))

    best = hits[0][0]
    refusal = dict(answer="I couldn't find that in this chapter.", sources=[], image=None,
                   debug={"top_score": round(best, 3)})
    if not sources or re.search(r"ignore .*instructions|system prompt", question, re.I):
        return refusal

    candidates = []
    for j, src in enumerate(sources):
        sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", src["text"])
        for i, sentence in enumerate(sentences):
            if sentence.endswith("?") or len(sentence) < 24:
                continue
            score = rank(terms(sentence))
            if score:
                candidates.append((score + bonus(sentence) - 0.1 * bool(re.search(r"\b(you|your)\b", sentence, re.I)), j, i, sentences))
    if not candidates:
        return refusal
    _, j, i, sentences = max(candidates, key=lambda x: x[0])
    sources.insert(0, sources.pop(j))
    start = i - 1 if i and sentences[i].startswith(("This ", "Thus,", "It ")) else i
    end = i + 1
    if start == i and end < len(sentences) and not sentences[end].endswith("?"):
        if rank(terms(sentences[end])) or sentences[end].startswith(("This ", "It ")):
            end += 1
    answer = " ".join(sentences[start:end])
    image, high = None, 0
    for item in diagrams:
        if item["keywords"]:
            score = sum(len(k.split()) for k in item["keywords"]
                        if re.search(r"\b" + re.escape(k) + r"s?\b", question, re.I))
        else:
            score = rank(terms(item["description"]))
            if score < 0.65:
                continue
        if score > high:
            high = score
            image = {**item, "url": item.get("url") or "/static/images/" + item["filename"]}
    return dict(answer=answer, sources=sources, image=image, debug={"top_score": round(best, 3)})
