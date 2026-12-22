"""The endpoints the knowledge API exposes.

None of them authenticates: like the other Kalisio services, the API is
reached through the API gateway, which validates the caller's JWT.
"""

from fastapi import APIRouter

import api.services.retrieval as retrieval
from api.schemas import AskRequest, AskResponse, Chunk, SearchRequest

router = APIRouter()


@router.get(
    "/health",
    summary="Health Check",
    description="Check the health status of the knowledge API.",
)
def health_check():
    return {"status": "ok"}


@router.post(
    "/ask",
    response_model=AskResponse,
    summary="Ask a question over the Kalisio corpus",
    description=(
        "Embed the question and its translations, retrieve the matching "
        "chunks from Qdrant, call the configured LLM, return a "
        "natural-language answer with its sources."
    ),
)
def ask(request: AskRequest):
    return retrieval.answer_question(request.question)


@router.post(
    "/search",
    response_model=list[Chunk],
    summary="Retrieve raw chunks from the Kalisio corpus",
    description=(
        "Embed the query and its translations, return the top-k matching "
        "chunks from Qdrant without calling the LLM. Intended for callers "
        "that compose their own prompt."
    ),
)
def search(request: SearchRequest):
    return retrieval.search_chunks(request.query, request.top_k)
