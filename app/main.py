import os
import tempfile
import uuid
from typing import Annotated

from dotenv import load_dotenv
from fastapi import FastAPI, Header, HTTPException, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from app import ingest, retrieval, llm

load_dotenv()

API_SECRET_KEY = os.getenv("API_SECRET_KEY")

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def _require_api_key(x_api_key: str) -> None:
    if not API_SECRET_KEY:
        raise HTTPException(status_code=500, detail="API_SECRET_KEY not configured")
    if x_api_key != API_SECRET_KEY:
        raise HTTPException(status_code=401, detail="Invalid API key")


class AskRequest(BaseModel):
    document_id: str
    question: str


@app.post("/upload", status_code=status.HTTP_200_OK)
async def upload(
    file: UploadFile,
    x_api_key: Annotated[str, Header()] = "",
):
    _require_api_key(x_api_key)

    suffix = os.path.splitext(file.filename or "")[-1] or ".pdf"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(await file.read())
        tmp_path = tmp.name

    try:
        document_id = str(uuid.uuid4())
        chunks_stored = ingest.ingest_pdf(tmp_path, document_id)
    finally:
        os.unlink(tmp_path)

    return {"document_id": document_id, "chunks_stored": chunks_stored}


@app.post("/ask")
async def ask(
    body: AskRequest,
    x_api_key: Annotated[str, Header()] = "",
):
    _require_api_key(x_api_key)

    chunks = retrieval.retrieve_chunks(body.question, body.document_id)
    if not chunks:
        raise HTTPException(status_code=404, detail="No relevant chunks found for this document")

    return StreamingResponse(
        llm.stream_llm(body.question, chunks),
        media_type="text/event-stream",
    )
