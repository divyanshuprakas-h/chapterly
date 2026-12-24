# Chapterly

Ask questions about a PDF, open the supporting page and turn answers into flashcards.

[Watch the 53-second screen recording](demo.mp4) · [Try the sample chapter](Sound.pdf)

The recording shows Chapterly answering two questions, opening a source passage, enlarging a diagram and reviewing flashcards.

## Start locally

Use Python 3.11–3.13. Run these commands from the repository root.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m uvicorn app.main:app
```

Open [Chapterly](http://127.0.0.1:8000). Choose **Try Sound.pdf**, ask “When do we hear a distinct echo?” and expand **Source · Page 8**. Select **Save card** and open **Cards** to practice. Changing chapters or refreshing clears the current conversation and deck.

## Two answer modes

- **Local search** runs by default with no external service. PyMuPDF extracts selectable text. Page-bounded chunks retain sentence overlap. The ranker weights uncommon question words more heavily and favors definitions. Answers quote one or two sentences. Weak matches return a refusal. Keyword matching can miss paraphrases or return a related but incomplete passage.
- **Ollama** adds semantic retrieval and generated explanations. Start Ollama, then run the commands below. Each upload uses the mode selected at indexing time. The app embeds passages using Nomic, ranks by cosine similarity and sends relevant passages to Llama. Check generated answers against the source excerpts.

```sh
ollama pull nomic-embed-text
ollama pull llama3.2:3b
USE_OLLAMA=1 python -m uvicorn app.main:app
```

Only the exact bundled chapter uses the six curated diagrams. Other uploads use embedded images with nearby text, which may miss complex illustrations. Scanned pages require OCR beforehand.

## API and tests

Open [interactive API docs](http://127.0.0.1:8000/docs). Use POST /sample or POST /upload (multipart field `file`, default 20 MB limit). Send the returned `topicId` and a `question` to POST /chat. GET /chapter/{topic_id} serves the original PDF. GET /images/{topic_id} lists its diagrams.

```sh
python -m pytest -q
# Optional Ollama evaluation, with both models installed
python -m scripts.eval Sound.pdf
```

Use only with trusted files on localhost. Each import persists its PDF, text and index under data/<topicId>/ until removed manually. Stop the server before removing a topic folder. Keep data/images.json. There is no authentication. Configuring a remote OLLAMA_URL sends content to that server.

## Credits

Built from the existing RAG-TUTOR workspace, including its Sound chapter and diagram assets. The chapter is from NCERT Science. [Apishrana/ai-tutor](https://github.com/Apishrana/ai-tutor) informed the sample and source inspection workflow. Check redistribution rights for the bundled textbook and illustrations before publishing.

## Vercel

The hosted entry point uses stateless chapter search. Uploaded PDFs (4 MB, 150 pages maximum) are processed in temporary storage. The browser sends the extracted passages with each question. Only the sample includes diagrams online. Run locally for Ollama and image extraction on custom uploads.
