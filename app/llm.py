import json
import os
from typing import Generator, List

from dotenv import load_dotenv
from mistralai.client import MistralClient
from mistralai.models.chat_completion import ChatMessage

load_dotenv()

MISTRAL_API_KEY = os.getenv("MISTRAL_API_KEY")
MODEL = "mistral-large-latest"

_mistral = MistralClient(api_key=MISTRAL_API_KEY)

SYSTEM_PROMPT = "Answer only using the provided context. If the answer isn't in the context, say so."


def _build_user_message(question: str, chunks: List[dict]) -> str:
    lines = ["Context:"]
    for i, chunk in enumerate(chunks, start=1):
        lines.append(f"[{i}] (page {chunk['page_number']}) {chunk['chunk_text']}")
    lines.append(f"\nQuestion: {question}")
    return "\n".join(lines)


def ask_llm(question: str, chunks: List[dict]) -> dict:
    user_message = _build_user_message(question, chunks)

    response = _mistral.chat(
        model=MODEL,
        messages=[
            ChatMessage(role="system", content=SYSTEM_PROMPT),
            ChatMessage(role="user", content=user_message),
        ],
    )

    answer = response.choices[0].message.content
    sources = sorted({chunk["page_number"] for chunk in chunks})

    return {"answer": answer, "sources": sources}


def stream_llm(question: str, chunks: List[dict]) -> Generator[str, None, None]:
    user_message = _build_user_message(question, chunks)
    sources = sorted({chunk["page_number"] for chunk in chunks})

    for chunk in _mistral.chat_stream(
        model=MODEL,
        messages=[
            ChatMessage(role="system", content=SYSTEM_PROMPT),
            ChatMessage(role="user", content=user_message),
        ],
    ):
        token = chunk.choices[0].delta.content
        if token:
            yield f"data: {json.dumps({'token': token})}\n\n"

    yield f"data: {json.dumps({'sources': sources})}\n\n"
    yield "data: [DONE]\n\n"
