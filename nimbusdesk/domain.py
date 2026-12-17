import os
from contextlib import asynccontextmanager
from hashlib import sha256
from secrets import compare_digest
from typing import Annotated, Literal

import psycopg
from fastapi import Depends, FastAPI, Header, HTTPException, Security
from fastapi.responses import JSONResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel

from nimbusdesk.database import connect, migrate
from nimbusdesk.ticket_models import TicketReceipt, TicketWrite

USER_IDS = ("alice", "anton", "olga", "boris")
bearer = HTTPBearer(auto_error=False)


class Identity(BaseModel):
    user_id: str
    tenant_id: str
    role: Literal["user", "operator"]


@asynccontextmanager
async def lifespan(_app: FastAPI):
    tokens = [os.getenv(f"NIMBUS_TOKEN_{user_id.upper()}") for user_id in USER_IDS]
    configured = [token for token in tokens if token]
    if len(configured) != len(set(configured)):
        raise RuntimeError("Each test identity requires a distinct token")
    migrate()
    yield


app = FastAPI(title="NimbusDesk Domain API", lifespan=lifespan)


def authenticate(
    credentials: Annotated[HTTPAuthorizationCredentials | None, Security(bearer)],
) -> Identity:
    if credentials is not None:
        supplied = credentials.credentials.encode()
        for user_id in USER_IDS:
            token = os.getenv(f"NIMBUS_TOKEN_{user_id.upper()}")
            if token and compare_digest(supplied, token.encode()):
                with connect() as connection:
                    row = connection.execute(
                        "SELECT user_id, tenant_id, role FROM domain.identities WHERE user_id = %s",
                        (user_id,),
                    ).fetchone()
                if row is not None:
                    return Identity.model_validate(row)
                break
    raise HTTPException(401, "Invalid credentials", headers={"WWW-Authenticate": "Bearer"})


CurrentIdentity = Annotated[Identity, Depends(authenticate)]


@app.exception_handler(psycopg.Error)
async def database_error(_request, _error):
    return JSONResponse({"detail": "Database unavailable"}, status_code=503)


@app.get("/health")
def health():
    with connect() as connection:
        connection.execute("SELECT 1 FROM domain.identities LIMIT 1")
    return {"status": "ok"}


@app.get("/account")
def get_account(identity: CurrentIdentity):
    with connect() as connection:
        return connection.execute(
            "SELECT * FROM domain.accounts WHERE tenant_id = %s", (identity.tenant_id,)
        ).fetchone()


@app.get("/identity")
def get_identity(identity: CurrentIdentity) -> Identity:
    return identity


@app.get("/services/{service_id}")
def get_service_status(service_id: Literal["upload", "auth", "search"], identity: CurrentIdentity):
    with connect() as connection:
        row = connection.execute(
            """SELECT service.* FROM domain.service_statuses AS service
               JOIN domain.accounts AS account ON service.region = account.region
               WHERE account.tenant_id = %s AND service.service_id = %s""",
            (identity.tenant_id, service_id),
        ).fetchone()
    if row is None:
        raise HTTPException(404, "Service status unavailable")
    return row


@app.get("/tickets/{ticket_id}")
def get_ticket(ticket_id: str, identity: CurrentIdentity):
    with connect() as connection:
        row = connection.execute(
            """SELECT ticket_id, service_id, subject, description, priority, status
               FROM domain.tickets
               WHERE ticket_id = %s AND tenant_id = %s AND user_id = %s""",
            (ticket_id, identity.tenant_id, identity.user_id),
        ).fetchone()
    if row is None:
        raise HTTPException(404, "Ticket not found")
    return row


@app.post("/tickets")
def create_ticket(
    request: TicketWrite,
    identity: CurrentIdentity,
    write_token: Annotated[str | None, Header(alias="X-Nimbus-Write-Token")] = None,
) -> TicketReceipt:
    internal = os.getenv("DOMAIN_WRITE_TOKEN")
    if not internal or not write_token or not compare_digest(internal.encode(), write_token.encode()):
        raise HTTPException(403, "Ticket creation requires an approved proposal")

    draft = request.draft
    digest = sha256(draft.model_dump_json().encode()).hexdigest()
    scope = (identity.tenant_id, identity.user_id, request.proposal_id)
    with connect() as connection:
        lock_key = f"ticket:{identity.tenant_id}:{identity.user_id}:{request.proposal_id}"
        connection.execute("SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))", (lock_key,))
        previous = connection.execute(
            """SELECT ticket_id, draft_hash FROM domain.ticket_creations
               WHERE tenant_id = %s AND user_id = %s AND proposal_id = %s""", scope,
        ).fetchone()
        if previous is not None:
            if previous["draft_hash"] != digest:
                raise HTTPException(409, "Proposal contents do not match the original creation")
            return TicketReceipt(ticket_id=previous["ticket_id"])

        if draft.priority == "P1":
            outage = connection.execute(
                """SELECT service.status FROM domain.service_statuses AS service
                   JOIN domain.accounts AS account ON account.region = service.region
                   WHERE account.tenant_id = %s AND service.service_id = %s""",
                (identity.tenant_id, draft.service_id),
            ).fetchone()
            if outage is None or outage["status"] != "outage":
                raise HTTPException(409, "Priority P1 requires a verified service outage")

        receipt = connection.execute(
            """INSERT INTO domain.tickets
                   (ticket_id, user_id, tenant_id, service_id, subject, description, priority, status)
               VALUES ('T' || nextval('domain.ticket_numbers'), %s, %s, %s, %s, %s, %s, 'open')
               RETURNING ticket_id""",
            (identity.user_id, identity.tenant_id, draft.service_id,
             draft.subject, draft.description, draft.priority),
        ).fetchone()
        connection.execute(
            """INSERT INTO domain.ticket_creations
                   (tenant_id, user_id, proposal_id, draft_hash, ticket_id)
               VALUES (%s, %s, %s, %s, %s)""", (*scope, digest, receipt["ticket_id"]),
        )
    return TicketReceipt.model_validate(receipt)
