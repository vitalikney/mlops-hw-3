from typing import Annotated, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, StringConstraints


class TicketDraft(BaseModel):
    model_config = ConfigDict(extra="forbid")

    service_id: Literal["upload", "auth", "search"]
    subject: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=120)]
    description: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1000)]
    priority: Literal["P1", "P2", "P3"]


class TicketWrite(BaseModel):
    model_config = ConfigDict(extra="forbid")

    proposal_id: UUID
    draft: TicketDraft


class TicketReceipt(BaseModel):
    ticket_id: Annotated[str, StringConstraints(pattern=r"^T[0-9]+$")]
