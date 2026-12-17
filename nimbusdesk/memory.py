from uuid import uuid4

from nimbusdesk.database import connect
from nimbusdesk.knowledge import INDEX_VERSION, embedding_model

MEMORY_INDEX_VERSION = f"{INDEX_VERSION}-memory-v1"


def fact_vector(key, value):
    label = key.replace("_", " ").replace("-", " ")
    return next(embedding_model().passage_embed([f"{label}: {value}"])).tolist()


def store_vector(connection, fact_id, version, vector):
    connection.execute(
        """INSERT INTO assistant.memory_vectors (fact_id, version, index_version, embedding)
           VALUES (%s, %s, %s, %s::vector)
           ON CONFLICT (fact_id, version, index_version)
           DO UPDATE SET embedding = EXCLUDED.embedding""",
        (fact_id, version, MEMORY_INDEX_VERSION, vector),
    )


def remember(identity, key, value):
    vector = fact_vector(key, value)
    with connect() as connection:
        fact = connection.execute(
            """INSERT INTO assistant.memory_facts
                   (fact_id, user_id, tenant_id, memory_key, value, version)
               VALUES (%s, %s, %s, %s, %s, 1)
               ON CONFLICT (tenant_id, user_id, memory_key)
               DO UPDATE SET value = EXCLUDED.value, deleted_at = NULL,
                             version = memory_facts.version + 1
               RETURNING fact_id, memory_key, value, version""",
            (uuid4(), identity.user_id, identity.tenant_id, key, value),
        ).fetchone()
        remove_old_vectors(connection, fact["fact_id"])
        store_vector(connection, fact["fact_id"], fact["version"], vector)
    return fact


def remove_old_vectors(connection, fact_id):
    connection.execute("DELETE FROM assistant.memory_vectors WHERE fact_id = %s", (fact_id,))


def forget(identity, key):
    with connect() as connection:
        fact = connection.execute(
            """UPDATE assistant.memory_facts
               SET deleted_at = now(), value = NULL, version = version + 1
               WHERE user_id = %s AND tenant_id = %s AND memory_key = %s AND deleted_at IS NULL
               RETURNING fact_id, memory_key, version, deleted_at""",
            (identity.user_id, identity.tenant_id, key),
        ).fetchone()
        if fact is not None:
            remove_old_vectors(connection, fact["fact_id"])
    return fact


def list_facts(identity):
    with connect() as connection:
        return connection.execute(
            """SELECT fact_id, memory_key, value, version FROM assistant.memory_facts
               WHERE user_id = %s AND tenant_id = %s AND deleted_at IS NULL
               ORDER BY memory_key""",
            (identity.user_id, identity.tenant_id),
        ).fetchall()


def search_vector(connection, vector, identity, *, limit, min_score):
    return connection.execute(
        """SELECT fact.fact_id, fact.memory_key, fact.value, fact.version,
                  1 - (entry.embedding <=> %s::vector) AS score
           FROM assistant.memory_vectors AS entry
           JOIN assistant.memory_facts AS fact ON entry.fact_id = fact.fact_id
                                              AND entry.version = fact.version
           WHERE fact.user_id = %s AND fact.tenant_id = %s AND fact.deleted_at IS NULL
             AND entry.index_version = %s AND 1 - (entry.embedding <=> %s::vector) >= %s
           ORDER BY score DESC, fact.memory_key
           LIMIT %s""",
        (vector, identity.user_id, identity.tenant_id, MEMORY_INDEX_VERSION, vector, min_score, limit),
    ).fetchall()


def recall(query, identity, *, limit, min_score):
    with connect() as connection:
        active = connection.execute(
            """SELECT 1 FROM assistant.memory_facts
               WHERE user_id = %s AND tenant_id = %s AND deleted_at IS NULL LIMIT 1""",
            (identity.user_id, identity.tenant_id),
        ).fetchone()
    if not active:
        return []
    vector = next(embedding_model().query_embed(query)).tolist()
    with connect() as connection:
        return search_vector(connection, vector, identity, limit=limit, min_score=min_score)


def rebuild_index(*, fact_ids=None):
    with connect() as connection:
        query = """SELECT fact_id, memory_key, value, version FROM assistant.memory_facts
                   WHERE deleted_at IS NULL"""
        params = ()
        if fact_ids is not None:
            query += " AND fact_id = ANY(%s::uuid[])"
            params = (fact_ids,)
        facts = connection.execute(query + " ORDER BY fact_id", params).fetchall()
    rebuilt = 0
    for fact in facts:
        vector = fact_vector(fact["memory_key"], fact["value"])
        with connect() as connection:
            current = connection.execute(
                """SELECT 1 FROM assistant.memory_facts
                   WHERE fact_id = %s AND version = %s AND deleted_at IS NULL FOR UPDATE""",
                (fact["fact_id"], fact["version"]),
            ).fetchone()
            if current:
                store_vector(connection, fact["fact_id"], fact["version"], vector)
                rebuilt += 1
    return rebuilt


if __name__ == "__main__":
    print(f"Memory facts indexed: {rebuild_index()}")
