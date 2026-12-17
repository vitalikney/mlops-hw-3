import asyncio
import os
from contextlib import aclosing
from time import monotonic
from typing import Annotated
from uuid import UUID

import httpx
import psycopg
from fastapi import Depends, FastAPI, Header, HTTPException, Path, Security
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from nimbusdesk.agent import CONFIG as DIALOGUE_CONFIG
from nimbusdesk.agent import stream_turn
from nimbusdesk.database import connect
from nimbusdesk.dialogues import (
    DialogueBusy, DialogueNotFound, ServerBusy, TurnConflict, TurnReplay,
    create_dialogue, get_turns, start_turn,
)
from nimbusdesk.domain import Identity
from nimbusdesk.knowledge import SearchResponse, search
from nimbusdesk.memory import forget, list_facts, recall, remember
from nimbusdesk.proposals import (
    ProposalConflict, ProposalNotFound, approve, complete_proposal,
    get_latest_proposal, save_proposal, send_approved_ticket,
)
from nimbusdesk.support import CONFIG, domain_get, event, make_client, upload_answer
from nimbusdesk.telemetry import current_usage, span
from nimbusdesk.ticket_models import TicketDraft, TicketReceipt

app = FastAPI(title="NimbusDesk Support")
bearer = HTTPBearer(auto_error=False)


class KnowledgeQuery(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: Annotated[str, StringConstraints(strip_whitespace=True)] = Field(
        min_length=1, max_length=1000
    )


async def authenticate(
    credentials: Annotated[HTTPAuthorizationCredentials | None, Security(bearer)],
) -> tuple[Identity, str]:
    if credentials is None:
        raise HTTPException(401, "Invalid credentials", headers={"WWW-Authenticate": "Bearer"})
    token = credentials.credentials
    try:
        async with make_client() as client:
            return Identity.model_validate(await domain_get(client, "/identity", token)), token
    except (httpx.HTTPError, ValueError) as error:
        raise HTTPException(503, "Identity service unavailable") from error


Session = Annotated[tuple[Identity, str], Depends(authenticate)]
MemoryKey = Annotated[str, Path(pattern=r"^[a-z][a-z0-9_-]{0,63}$")]
KeyHeader = Header(alias="Idempotency-Key", pattern=r"^[a-zA-Z0-9_.:-]{1,128}$")
ConfirmationKey = Annotated[str, KeyHeader]
MessageKey = Annotated[str | None, KeyHeader]


def event_stream(events):
    return StreamingResponse(
        events, media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


class MemoryValue(BaseModel):
    model_config = ConfigDict(extra="forbid")

    value: Annotated[str, StringConstraints(strip_whitespace=True)] = Field(
        min_length=1, max_length=400
    )


@app.get("/memory")
def saved_memory(session: Session):
    identity, _ = session
    return {"facts": list_facts(identity)}


@app.put("/memory/{memory_key}")
def save_memory(memory_key: MemoryKey, request: MemoryValue, session: Session):
    identity, _ = session
    try:
        return remember(identity, memory_key, request.value)
    except (OSError, RuntimeError, ValueError) as error:
        raise HTTPException(503, "Memory embedding unavailable") from error


@app.delete("/memory/{memory_key}")
def delete_memory(memory_key: MemoryKey, session: Session):
    identity, _ = session
    fact = forget(identity, memory_key)
    if fact is None:
        raise HTTPException(404, "Memory fact not found")
    return fact


@app.post("/memory/search")
def search_memory(request: KnowledgeQuery, session: Session):
    identity, _ = session
    try:
        return {"facts": recall(
            request.query, identity, limit=DIALOGUE_CONFIG["memory_limit"],
            min_score=DIALOGUE_CONFIG["memory_min_score"],
        )}
    except (OSError, RuntimeError, ValueError) as error:
        raise HTTPException(503, "Memory embedding unavailable") from error


@app.post("/dialogues", status_code=201)
def new_dialogue(session: Session):
    identity, _ = session
    return {"dialogue_id": create_dialogue(identity)}


@app.get("/dialogues/{dialogue_id}")
def dialogue_history(dialogue_id: UUID, session: Session):
    identity, _ = session
    try:
        return {"dialogue_id": dialogue_id, "turns": get_turns(dialogue_id, identity)}
    except DialogueNotFound as error:
        raise HTTPException(404, "Dialogue not found") from error


@app.get("/dialogues/{dialogue_id}/proposal")
def latest_proposal(dialogue_id: UUID, session: Session):
    identity, _ = session
    try:
        proposal = get_latest_proposal(dialogue_id, identity)
    except DialogueNotFound as error:
        raise HTTPException(404, "Dialogue not found") from error
    if proposal is None:
        raise HTTPException(404, "No proposal for this dialogue")
    return proposal


@app.post("/dialogues/{dialogue_id}/proposals", status_code=201)
def put_proposal(dialogue_id: UUID, draft: TicketDraft, session: Session):
    identity, _ = session
    try:
        return save_proposal(dialogue_id, identity, draft)
    except DialogueNotFound as error:
        raise HTTPException(404, "Dialogue not found") from error


@app.post("/dialogues/{dialogue_id}/proposals/{proposal_id}/confirm")
async def confirm_proposal(
    dialogue_id: UUID, proposal_id: UUID, key: ConfirmationKey, session: Session,
) -> TicketReceipt:
    identity, token = session
    write_token = os.getenv("DOMAIN_WRITE_TOKEN")
    if not write_token:
        raise HTTPException(503, "Ticket creation is not configured")
    try:
        proposal = await run_in_threadpool(approve, dialogue_id, proposal_id, identity, key)
    except (DialogueNotFound, ProposalNotFound) as error:
        raise HTTPException(404, "Proposal not found") from error
    except ProposalConflict as error:
        raise HTTPException(409, str(error)) from error
    if proposal["ticket_id"]:
        return TicketReceipt(ticket_id=proposal["ticket_id"])
    try:
        async with make_client() as client:
            receipt = await send_approved_ticket(client, token, write_token, proposal)
    except httpx.HTTPStatusError as error:
        if error.response.status_code == 409:
            raise HTTPException(409, "Ticket service rejected the draft") from error
        raise HTTPException(503, "Ticket result unavailable; retry with the same confirmation key") from error
    except (httpx.TransportError, ValueError) as error:
        raise HTTPException(503, "Ticket result unavailable; retry with the same confirmation key") from error
    await run_in_threadpool(complete_proposal, proposal_id, receipt.ticket_id)
    return receipt


@app.post("/dialogues/{dialogue_id}/messages", response_class=StreamingResponse)
async def send_message(
    dialogue_id: UUID, request: KnowledgeQuery, session: Session, key: MessageKey = None,
):
    started = monotonic()
    identity, token = session
    url = os.getenv("OLLAMA_URL")
    if not url:
        raise HTTPException(503, "Language model is not configured")
    try:
        request_id, history = await run_in_threadpool(
            start_turn, dialogue_id, identity, request.query, DIALOGUE_CONFIG["version"],
            DIALOGUE_CONFIG["request_timeout"], DIALOGUE_CONFIG["history_turns"],
            idempotency_key=key,
            parallel_limit=DIALOGUE_CONFIG["parallel_requests"],
        )
    except DialogueNotFound as error:
        raise HTTPException(404, "Dialogue not found") from error
    except DialogueBusy as error:
        raise HTTPException(409, "Another message is in progress") from error
    except ServerBusy as error:
        raise HTTPException(429, "Too many active messages", headers={"Retry-After": "1"}) from error
    except TurnConflict as error:
        raise HTTPException(409, str(error)) from error
    except TurnReplay as replay:
        previous = replay.turn
        return event_stream(iter((
            event("start", request_id=str(previous["request_id"]), config=previous["config_version"], replayed=True),
            event("text", text=previous["answer"]),
            event("done", replayed=True),
        )))

    async def stream():
        usage = current_usage.set({"llm_calls": 0})
        try:
            with span("dialogue.message", request_id=str(request_id), configuration=DIALOGUE_CONFIG["version"]):
                async with make_client() as client, aclosing(
                    stream_turn(client, url, identity, token, request_id, request.query, history, started,
                                dialogue_id=dialogue_id)
                ) as events:
                    async for item in events:
                        yield item
        finally:
            current_usage.reset(usage)

    return event_stream(stream())


@app.exception_handler(psycopg.Error)
async def database_error(_request, _error):
    return JSONResponse({"detail": "Database unavailable"}, status_code=503)


@app.post("/support/upload-limit", response_class=StreamingResponse)
async def answer_upload_limit(
    request: KnowledgeQuery,
    credentials: Annotated[HTTPAuthorizationCredentials | None, Security(bearer)],
):
    started = monotonic()
    if credentials is None:
        raise HTTPException(401, "Invalid credentials", headers={"WWW-Authenticate": "Bearer"})
    token = credentials.credentials
    try:
        async with make_client() as client:
            identity = Identity.model_validate(await domain_get(client, "/identity", token))
    except (httpx.HTTPError, ValueError) as error:
        raise HTTPException(503, "Identity service unavailable") from error
    url = os.getenv("OLLAMA_URL")
    if not url:
        raise HTTPException(503, "Language model is not configured")

    async def stream():
        with span("upload.answer", configuration=CONFIG["version"]):
            async with make_client() as client:
                async for item in upload_answer(client, url, identity, token, request.query, search, started):
                    yield item

    return event_stream(stream())


@app.post("/knowledge/search", response_model=SearchResponse)
def search_knowledge(
    request: KnowledgeQuery,
    credentials: Annotated[HTTPAuthorizationCredentials | None, Security(bearer)],
):
    if credentials is None:
        raise HTTPException(401, "Invalid credentials", headers={"WWW-Authenticate": "Bearer"})
    try:
        response = httpx.get(
            os.environ["DOMAIN_URL"] + "/identity",
            headers={"Authorization": f"Bearer {credentials.credentials}"},
            timeout=2,
        )
        if response.status_code == 401:
            raise HTTPException(401, "Invalid credentials", headers={"WWW-Authenticate": "Bearer"})
        response.raise_for_status()
        identity = Identity.model_validate(response.json())
        result = search(request.query, identity)
    except (httpx.HTTPError, psycopg.Error, OSError, RuntimeError, ValueError) as error:
        raise HTTPException(503, "Knowledge search unavailable") from error
    return SearchResponse(index_version=result.index_version, sources=result.sources)


def check_database():
    try:
        with connect() as connection:
            connection.execute("SELECT 1")
            vector = connection.execute(
                "SELECT 1 FROM pg_extension WHERE extname = 'vector'"
            ).fetchone()
        return {"postgres": "ok", "pgvector": "ok" if vector else "unavailable"}
    except psycopg.Error:
        return {"postgres": "unavailable", "pgvector": "unavailable"}


def check_http(url):
    try:
        response = httpx.get(url, timeout=1)
        response.raise_for_status()
    except httpx.HTTPError:
        return "unavailable"
    return "ok"


async def check_model():
    url = os.getenv("OLLAMA_URL")
    if not url:
        return "not_configured"
    try:
        async with asyncio.timeout(2), make_client() as client:
            response = await client.get(url + "/api/tags")
            response.raise_for_status()
        if any(model["name"] == CONFIG["model"] for model in response.json()["models"]):
            return "ok"
        return "model_missing"
    except (TimeoutError, httpx.HTTPError, ValueError, KeyError, TypeError):
        return "unavailable"


def dependency_checks():
    checks = check_database()
    checks["domain"] = check_http(os.environ["DOMAIN_URL"] + "/health")
    checks["traces"] = check_http(os.environ["TRACES_URL"])
    return checks


def readiness_response(checks, **extra):
    ready = all(result == "ok" for result in checks.values())
    return JSONResponse(
        {"status": "ok" if ready else "unavailable", **checks, **extra},
        status_code=200 if ready else 503,
    )


@app.get("/ready")
def ready():
    return readiness_response(dependency_checks())


@app.get("/health")
async def health():
    checks = await run_in_threadpool(dependency_checks)
    return readiness_response(checks, llm=await check_model())
