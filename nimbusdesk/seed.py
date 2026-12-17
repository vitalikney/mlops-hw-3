import json
from pathlib import Path

from nimbusdesk.database import connect

DATA = Path(__file__).resolve().parents[1] / "data"


def seed():
    state = json.loads((DATA / "service_state.json").read_text(encoding="utf-8"))
    documents = [
        json.loads(line)
        for line in (DATA / "knowledge.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    with connect() as connection, connection.cursor() as cursor:
        cursor.executemany(
            """INSERT INTO domain.accounts
               (tenant_id, name, plan, region, storage_used_gib, storage_limit_gib)
               VALUES (%(tenant_id)s, %(name)s, %(plan)s, %(region)s,
                       %(storage_used_gib)s, %(storage_limit_gib)s)
               ON CONFLICT DO NOTHING""",
            state["accounts"],
        )
        cursor.executemany(
            """INSERT INTO domain.identities (user_id, tenant_id, role)
               VALUES (%(user_id)s, %(tenant_id)s, %(role)s)
               ON CONFLICT DO NOTHING""",
            state["identities"],
        )
        cursor.executemany(
            """INSERT INTO domain.service_statuses
               (service_id, region, status, incident_id, description)
               VALUES (%(service_id)s, %(region)s, %(status)s, %(incident_id)s, %(description)s)
               ON CONFLICT DO NOTHING""",
            state["service_statuses"],
        )
        cursor.executemany(
            """INSERT INTO domain.tickets
               (ticket_id, user_id, tenant_id, service_id, subject, description, priority, status)
               VALUES (%(ticket_id)s, %(user_id)s, %(tenant_id)s, %(service_id)s,
                       %(subject)s, %(description)s, %(priority)s, %(status)s)
               ON CONFLICT DO NOTHING""",
            state["tickets"],
        )
        cursor.executemany(
            """INSERT INTO assistant.documents
               (document_id, version, title, content, scope, tenant_id, status, source_kind)
               VALUES (%(document_id)s, %(version)s, %(title)s, %(text)s, %(scope)s,
                       %(tenant_id)s, %(status)s, %(source_kind)s)
               ON CONFLICT DO NOTHING""",
            documents,
        )


if __name__ == "__main__":
    seed()
    print("Starter data loaded.")
