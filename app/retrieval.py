import os
from typing import List

from dotenv import load_dotenv
from mistralai.client import MistralClient
from qdrant_client import QdrantClient
from qdrant_client.models import Filter, FieldCondition, MatchValue

load_dotenv()

MISTRAL_API_KEY = os.getenv("MISTRAL_API_KEY")
QDRANT_HOST = os.getenv("QDRANT_HOST", "localhost")
QDRANT_PORT = int(os.getenv("QDRANT_PORT", "6333"))

COLLECTION_NAME = "documents"

_mistral = MistralClient(api_key=MISTRAL_API_KEY)
_qdrant = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)


def _embed(text: str) -> List[float]:
    response = _mistral.embeddings(model="mistral-embed", input=[text])
    return response.data[0].embedding


def retrieve_chunks(question: str, document_id: str, k: int = 5) -> List[dict]:
    vector = _embed(question)

    results = _qdrant.search(
        collection_name=COLLECTION_NAME,
        query_vector=vector,
        query_filter=Filter(
            must=[
                FieldCondition(
                    key="document_id",
                    match=MatchValue(value=document_id),
                )
            ]
        ),
        limit=k,
        with_payload=True,
    )

    return [
        {
            "chunk_text": hit.payload["chunk_text"],
            "page_number": hit.payload["page_number"],
            "score": hit.score,
        }
        for hit in results
    ]
