# PDF Chat with RAG (page-cited answers)

Upload PDFs, ask questions, get answers that cite the file name and page number.

## Stack (all free tier, API-based)
- **LLM + embeddings:** Google Gemini API (free key from https://aistudio.google.com/apikey)
- **Vector DB:** Qdrant Cloud free cluster (https://cloud.qdrant.io, 1 GB free; copy the cluster URL and API key)
- **UI:** Streamlit, **PDF parsing:** pypdf

## Setup
```bash
python -m venv venv && source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env        # then fill in your 3 keys
streamlit run app.py
```

## How it works
1. Each PDF page is extracted separately, so every chunk keeps its page number.
2. Chunks (~1000 chars, 200 overlap) are embedded with Gemini and stored in Qdrant with `{filename, page, text}`.
3. A question is embedded, the top 6 chunks from the selected PDFs are retrieved.
4. Gemini answers only from those chunks and cites `(file.pdf, p.N)`; the UI also lists the source passages.

## Notes
- Scanned/image-only PDFs have no text layer and need OCR first.
- Free tiers have rate limits; large PDFs may take a while to embed.
- If a model name is retired, set `CHAT_MODEL` / `EMBED_MODEL` in `.env`. If you change the embedding dimension in `rag.py`, use a new `QDRANT_COLLECTION` name.
- Re-uploading a file with the same name replaces its old chunks.
