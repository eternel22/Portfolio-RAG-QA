import os
import uuid
from typing import List

import tiktoken
import PyPDF2
from dotenv import load_dotenv
from mistralai.client import MistralClient
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

load_dotenv()

MISTRAL_API_KEY = os.getenv("MISTRAL_API_KEY")
QDRANT_HOST = os.getenv("QDRANT_HOST", "localhost")
QDRANT_PORT = int(os.getenv("QDRANT_PORT", "6333"))

COLLECTION_NAME = "documents"
CHUNK_SIZE = 500        # tokens
CHUNK_OVERLAP = 50      # tokens
EMBED_BATCH_SIZE = 100
EMBEDDING_DIM = 1024    # mistral-embed output dimension

# cl100k_base is a good general-purpose tokenizer (GPT-4 / ada-002);
# Mistral has no tiktoken codec, so this is the closest available approximation.
_tokenizer = tiktoken.get_encoding("cl100k_base")


def _extract_pages(file_path: str) -> List[tuple[int, str]]:
    pages = []
    with open(file_path, "rb") as f:
        reader = PyPDF2.PdfReader(f)
        for page_num, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""
            pages.append((page_num, text))
    return pages


def _chunk_text(text: str, page_number: int) -> List[dict]:
    token_ids = _tokenizer.encode(text)
    chunks = []
    start = 0
    while start < len(token_ids):
        window = token_ids[start : start + CHUNK_SIZE]
        chunk_text = _tokenizer.decode(window)
        if chunk_text.strip():
            chunks.append({"page_number": page_number, "chunk_text": chunk_text})
        start += CHUNK_SIZE - CHUNK_OVERLAP
    return chunks


def _embed_chunks(client: MistralClient, texts: List[str]) -> List[List[float]]:
    embeddings = []
    for i in range(0, len(texts), EMBED_BATCH_SIZE):
        batch = texts[i : i + EMBED_BATCH_SIZE]
        response = client.embeddings(model="mistral-embed", input=batch)
        embeddings.extend([e.embedding for e in response.data])
    return embeddings


def _ensure_collection(qdrant: QdrantClient) -> None:
    existing = {c.name for c in qdrant.get_collections().collections}
    if COLLECTION_NAME not in existing:
        qdrant.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(size=EMBEDDING_DIM, distance=Distance.COSINE),
        )


def ingest_pdf(file_path: str, document_id: str) -> int:
    mistral = MistralClient(api_key=MISTRAL_API_KEY)
    qdrant = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)

    _ensure_collection(qdrant)

    pages = _extract_pages(file_path)

    all_chunks: List[dict] = []
    for page_number, text in pages:
        all_chunks.extend(_chunk_text(text, page_number))

    if not all_chunks:
        return 0

    texts = [c["chunk_text"] for c in all_chunks]
    embeddings = _embed_chunks(mistral, texts)

    points = [
        PointStruct(
            id=str(uuid.uuid4()),
            vector=embedding,
            payload={
                "document_id": document_id,
                "page_number": chunk["page_number"],
                "chunk_text": chunk["chunk_text"],
            },
        )
        for chunk, embedding in zip(all_chunks, embeddings)
    ]

    qdrant.upsert(collection_name=COLLECTION_NAME, points=points)

    return len(points)
