import os
from uuid import uuid4

import httpx
from psycopg.types.json import Jsonb

from nimbusdesk.database import connect
from nimbusdesk.dialogues import require_owner
from nimbusdesk.telemetry import span
from nimbusdesk.ticket_models import TicketDraft, TicketReceipt, TicketWrite


class ProposalNotFound(Exception):
    pass


class ProposalConflict(Exception):
    pass


def get_latest_proposal(dialogue_id, identity):
    with connect() as connection:
        require_owner(connection, dialogue_id, identity)
        return connection.execute(
            """SELECT proposal_id, draft, state, ticket_id FROM assistant.ticket_proposals
               WHERE dialogue_id = %s ORDER BY created_at DESC, proposal_id DESC LIMIT 1""",
            (dialogue_id,),
        ).fetchone()


def save_proposal(dialogue_id, identity, draft, *, replaces=None):
    with connect() as connection:
        require_owner(connection, dialogue_id, identity, lock=True)
        previous = connection.execute(
            """UPDATE assistant.ticket_proposals SET state = 'superseded'
               WHERE dialogue_id = %s AND state = 'pending' RETURNING proposal_id""",
            (dialogue_id,),
        ).fetchone()
        if replaces is not None and (previous is None or previous["proposal_id"] != replaces):
            raise ProposalConflict("The proposal changed. Review the current version.")
        return connection.execute(
            """INSERT INTO assistant.ticket_proposals (proposal_id, dialogue_id, draft, state)
               VALUES (%s, %s, %s, 'pending') RETURNING proposal_id, draft, state, ticket_id""",
            (uuid4(), dialogue_id, Jsonb(draft.model_dump())),
        ).fetchone()


def approve(dialogue_id, proposal_id, identity, key):
    with connect() as connection:
        require_owner(connection, dialogue_id, identity, lock=True)
        proposal = connection.execute(
            """SELECT proposal_id, draft, state, ticket_id FROM assistant.ticket_proposals
               WHERE dialogue_id = %s AND proposal_id = %s""",
            (dialogue_id, proposal_id),
        ).fetchone()
        if proposal is None:
            raise ProposalNotFound
        if proposal["state"] == "superseded":
            raise ProposalConflict("The proposal was replaced. Confirm the new version.")

        scope = (identity.tenant_id, identity.user_id, key)
        connection.execute(
            """INSERT INTO assistant.ticket_confirmations (tenant_id, user_id, idempotency_key, proposal_id)
               VALUES (%s, %s, %s, %s) ON CONFLICT DO NOTHING""",
            (*scope, proposal_id),
        )
        confirmation = connection.execute(
            """SELECT proposal_id FROM assistant.ticket_confirmations
               WHERE tenant_id = %s AND user_id = %s AND idempotency_key = %s""", scope,
        ).fetchone()
        if confirmation["proposal_id"] != proposal_id:
            raise ProposalConflict("The confirmation key is already used for another proposal.")
        if proposal["state"] == "pending":
            connection.execute(
                """UPDATE assistant.ticket_proposals SET state = 'approved' WHERE proposal_id = %s""",
                (proposal_id,),
            )
        return proposal


def complete_proposal(proposal_id, ticket_id):
    with connect() as connection:
        result = connection.execute(
            """UPDATE assistant.ticket_proposals SET state = 'created', ticket_id = %s
               WHERE proposal_id = %s AND
                     (state = 'approved' OR (state = 'created' AND ticket_id = %s))""",
            (ticket_id, proposal_id, ticket_id),
        )
        if result.rowcount != 1:
            raise ProposalConflict("The ticket result does not match the approved proposal.")


async def send_approved_ticket(client, user_token, write_token, proposal):
    body = TicketWrite(
        proposal_id=proposal["proposal_id"], draft=TicketDraft.model_validate(proposal["draft"])
    )
    url = os.environ["DOMAIN_URL"] + "/tickets"
    headers = {"Authorization": f"Bearer {user_token}", "X-Nimbus-Write-Token": write_token}
    for attempt in range(2):
        try:
            with span("domain.create_ticket", attempt=attempt + 1) as call:
                response = await client.post(url, headers=headers, json=body.model_dump(mode="json"), timeout=3)
                call.set_attribute("http.status_code", response.status_code)
                response.raise_for_status()
                return TicketReceipt.model_validate(response.json())
        except httpx.TransportError:
            if attempt:
                raise
        except httpx.HTTPStatusError as error:
            if attempt or error.response.status_code not in (429, 502, 503, 504):
                raise
