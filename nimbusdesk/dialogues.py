from uuid import uuid4

from nimbusdesk.database import connect


class DialogueNotFound(Exception):
    pass


class DialogueBusy(Exception):
    pass


class ServerBusy(Exception):
    pass


class TurnConflict(Exception):
    pass


class TurnReplay(Exception):
    def __init__(self, turn):
        super().__init__()
        self.turn = turn


def create_dialogue(identity):
    dialogue_id = uuid4()
    with connect() as connection:
        connection.execute(
            """INSERT INTO assistant.dialogues (dialogue_id, user_id, tenant_id)
               VALUES (%s, %s, %s)""",
            (dialogue_id, identity.user_id, identity.tenant_id),
        )
    return dialogue_id


def require_owner(connection, dialogue_id, identity, *, lock=False):
    query = """SELECT dialogue_id FROM assistant.dialogues
               WHERE dialogue_id = %s AND user_id = %s AND tenant_id = %s"""
    if lock:
        query += " FOR UPDATE"
    owner = connection.execute(
        query, (dialogue_id, identity.user_id, identity.tenant_id)
    ).fetchone()
    if owner is None:
        raise DialogueNotFound


def get_turns(dialogue_id, identity, limit=30):
    with connect() as connection:
        require_owner(connection, dialogue_id, identity)
        rows = connection.execute(
            """SELECT request_id, question, answer, config_version, created_at,
                      CASE WHEN state = 'running' AND expires_at < now()
                           THEN 'failed' ELSE state END AS state
               FROM assistant.turns WHERE dialogue_id = %s
               ORDER BY created_at DESC, request_id DESC LIMIT %s""",
            (dialogue_id, limit),
        ).fetchall()
    return list(reversed(rows))


def start_turn(
    dialogue_id, identity, question, version, timeout, history_limit,
    *, idempotency_key=None, parallel_limit=8,
):
    request_id = uuid4()
    with connect() as connection:
        require_owner(connection, dialogue_id, identity, lock=True)
        connection.execute(
            """UPDATE assistant.turns SET state = 'failed', finished_at = now()
               WHERE dialogue_id = %s AND state = 'running' AND expires_at < now()""",
            (dialogue_id,),
        )
        if idempotency_key is not None:
            previous = connection.execute(
                """SELECT request_id, question, answer, config_version, state FROM assistant.turns
                   WHERE dialogue_id = %s AND idempotency_key = %s""",
                (dialogue_id, idempotency_key),
            ).fetchone()
            if previous:
                if previous["question"] != question:
                    raise TurnConflict("The key is already used for a different question.")
                if previous["state"] == "completed":
                    raise TurnReplay(previous)
                if previous["state"] == "running":
                    raise DialogueBusy
                raise TurnConflict("The prior request did not complete. Start a new request with a new key.")
        running = connection.execute(
            """SELECT 1 FROM assistant.turns WHERE dialogue_id = %s AND state = 'running'""",
            (dialogue_id,),
        ).fetchone()
        if running:
            raise DialogueBusy
        connection.execute("SELECT pg_advisory_xact_lock(hashtextextended('dialogue admission', 0))")
        count = connection.execute(
            "SELECT count(*) AS total FROM assistant.turns WHERE state = 'running' AND expires_at >= now()"
        ).fetchone()
        if count["total"] >= parallel_limit:
            raise ServerBusy
        history = connection.execute(
            """SELECT question, answer FROM assistant.turns
               WHERE dialogue_id = %s AND state = 'completed' AND NOT used_memory
               ORDER BY created_at DESC, request_id DESC LIMIT %s""",
            (dialogue_id, history_limit),
        ).fetchall()
        connection.execute(
            """INSERT INTO assistant.turns
                   (request_id, dialogue_id, question, config_version, state, expires_at, idempotency_key)
               VALUES (%s, %s, %s, %s, 'running', now() + %s * interval '1 second', %s)""",
            (request_id, dialogue_id, question, version, timeout + 15, idempotency_key),
        )
    return request_id, list(reversed(history))


def finish_turn(request_id, state, answer=None, *, used_memory=False):
    with connect() as connection:
        result = connection.execute(
            """UPDATE assistant.turns SET state = %s, answer = %s, used_memory = %s,
                                         finished_at = now()
               WHERE request_id = %s AND state = 'running'""",
            (state, answer if state == "completed" else None, used_memory, request_id),
        )
        return result.rowcount == 1
