"""Core RAG logic: PDF parsing, chunking, embeddings (Gemini), vector store (Qdrant Cloud), answering (Gemini)."""
import io
import os
import time
import uuid
from functools import lru_cache

from google import genai
from google.genai import types
from pypdf import PdfReader
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchAny,
    MatchValue,
    PayloadSchemaType,
    PointStruct,
    VectorParams,
)

EMBED_MODEL = os.getenv("EMBED_MODEL", "gemini-embedding-001")
CHAT_MODEL = os.getenv("CHAT_MODEL", "gemini-3.5-flash-lite")
# tried in order if a model is retired / unavailable (404)
CHAT_FALLBACKS = ["gemini-3.5-flash-lite", "gemini-3.5-flash", "gemini-2.5-flash-lite", "gemini-2.5-flash"]
EMBED_DIM = 768
COLLECTION = os.getenv("QDRANT_COLLECTION", "pdf_chunks")

CHUNK_SIZE = 1000      # characters
CHUNK_OVERLAP = 200


@lru_cache(maxsize=1)
def get_genai() -> genai.Client:
    return genai.Client(
        api_key=os.environ["GEMINI_API_KEY"],
        http_options=types.HttpOptions(timeout=120_000),  # 120 s, in milliseconds
    )


@lru_cache(maxsize=1)
def get_qdrant() -> QdrantClient:
    """Qdrant Cloud if QDRANT_URL is set, otherwise a free local on-disk database (./qdrant_data)."""
    url = os.getenv("QDRANT_URL", "").strip()
    if url and "your-cluster" not in url:
        return QdrantClient(url=url, api_key=os.getenv("QDRANT_API_KEY"))
    return QdrantClient(path=os.getenv("QDRANT_LOCAL_PATH", "qdrant_data"))


def ensure_collection(qdrant: QdrantClient) -> None:
    existing = [c.name for c in qdrant.get_collections().collections]
    if COLLECTION not in existing:
        qdrant.create_collection(
            collection_name=COLLECTION,
            vectors_config=VectorParams(size=EMBED_DIM, distance=Distance.COSINE),
        )
        qdrant.create_payload_index(COLLECTION, "filename", PayloadSchemaType.KEYWORD)


# ---------- ingestion ----------
def extract_pages(file_bytes: bytes) -> list[tuple[int, str]]:
    """Return [(page_number starting at 1, text)] for pages that contain text."""
    reader = PdfReader(io.BytesIO(file_bytes))
    pages = []
    for i, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            pages.append((i, text))
    return pages


def chunk_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    text = " ".join(text.split())
    chunks, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):  # try to break at a sentence/space boundary
            cut = max(text.rfind(". ", start, end), text.rfind(" ", start, end))
            if cut > start + size // 2:
                end = cut + 1
        chunks.append(text[start:end].strip())
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return [c for c in chunks if c]


def embed(client: genai.Client, texts: list[str], task_type: str) -> list[list[float]]:
    vectors = []
    for i in range(0, len(texts), 20):
        batch = texts[i : i + 20]
        for attempt in range(4):
            try:
                res = client.models.embed_content(
                    model=EMBED_MODEL,
                    contents=batch,
                    config=types.EmbedContentConfig(task_type=task_type, output_dimensionality=EMBED_DIM),
                )
                break
            except Exception:
                if attempt == 3:
                    raise
                time.sleep(2 * (attempt + 1) ** 2)  # back off: 2s, 8s, 18s (also helps with rate limits)
        vectors.extend(e.values for e in res.embeddings)
    return vectors


def ingest_pdf(filename: str, file_bytes: bytes, progress=None) -> int:
    """Parse, chunk, embed and store a PDF. Returns number of chunks stored."""
    client, qdrant = get_genai(), get_qdrant()
    ensure_collection(qdrant)

    pages = extract_pages(file_bytes)
    if not pages:
        raise ValueError(f"No extractable text in '{filename}' (scanned PDF? OCR is needed).")

    records = []  # (page, chunk)
    for page_no, text in pages:
        for chunk in chunk_text(text):
            records.append((page_no, chunk))

    # replace any previous version of this file
    delete_document(filename)

    vectors = embed(client, [c for _, c in records], "RETRIEVAL_DOCUMENT")
    points = [
        PointStruct(
            id=str(uuid.uuid4()),
            vector=vec,
            payload={"filename": filename, "page": page, "text": chunk},
        )
        for (page, chunk), vec in zip(records, vectors)
    ]
    for i in range(0, len(points), 100):
        qdrant.upsert(COLLECTION, points=points[i : i + 100])
        if progress:
            progress(min(i + 100, len(points)) / len(points))
    return len(points)


# ---------- document management ----------
def list_documents() -> list[str]:
    qdrant = get_qdrant()
    ensure_collection(qdrant)
    names, offset = set(), None
    while True:
        points, offset = qdrant.scroll(
            COLLECTION, limit=500, offset=offset, with_payload=["filename"], with_vectors=False
        )
        names.update(p.payload["filename"] for p in points)
        if offset is None:
            break
    return sorted(names)


def delete_document(filename: str) -> None:
    qdrant = get_qdrant()
    qdrant.delete(
        COLLECTION,
        points_selector=Filter(must=[FieldCondition(key="filename", match=MatchValue(value=filename))]),
    )


# ---------- retrieval + answer ----------
def retrieve(question: str, filenames: list[str], k: int = 6):
    client, qdrant = get_genai(), get_qdrant()
    qvec = embed(client, [question], "RETRIEVAL_QUERY")[0]
    flt = Filter(must=[FieldCondition(key="filename", match=MatchAny(any=filenames))])
    return qdrant.query_points(COLLECTION, query=qvec, limit=k, query_filter=flt, with_payload=True).points


SYSTEM_PROMPT = """You answer questions using ONLY the provided context excerpts from PDF documents.
Rules:
- Each excerpt is labelled [filename, p.N]. After every claim, cite its source like (filename, p.N).
- If several excerpts support a claim, cite all of them.
- If the context does not contain the answer, say you could not find it in the uploaded documents. Do not guess.
- Be concise and clear."""


def answer(question: str, filenames: list[str], history: list[dict] | None = None, k: int = 6):
    """Returns (answer_text, source_points)."""
    hits = retrieve(question, filenames, k)
    if not hits:
        return "I couldn't find anything relevant in the selected documents.", []

    context = "\n\n".join(
        f"[{h.payload['filename']}, p.{h.payload['page']}]\n{h.payload['text']}" for h in hits
    )
    convo = ""
    for m in (history or [])[-6:]:
        convo += f"{m['role'].capitalize()}: {m['content']}\n"

    prompt = f"Context:\n{context}\n\nConversation so far:\n{convo}\nQuestion: {question}\nAnswer:"
    client = get_genai()
    config = types.GenerateContentConfig(system_instruction=SYSTEM_PROMPT, temperature=0.2)
    last_err = None
    for model in [CHAT_MODEL] + [m for m in CHAT_FALLBACKS if m != CHAT_MODEL]:
        try:
            res = client.models.generate_content(model=model, contents=prompt, config=config)
            return res.text, hits
        except Exception as e:
            if "404" in str(e) or "NOT_FOUND" in str(e):  # model retired/unavailable -> try next
                last_err = e
                continue
            raise
    raise RuntimeError(f"No available Gemini chat model worked. Last error: {last_err}")
