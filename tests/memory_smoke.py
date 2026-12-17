import unittest
from unittest.mock import patch
from uuid import uuid4

from nimbusdesk.database import connect
from nimbusdesk.domain import Identity
from nimbusdesk.memory import forget, list_facts, rebuild_index, remember, search_vector, store_vector

ALICE = Identity(user_id="alice", tenant_id="aurora", role="user")
OLGA = Identity(user_id="olga", tenant_id="aurora", role="operator")
BORIS = Identity(user_id="boris", tenant_id="borealis", role="user")
VECTOR = [1.0] + [0.0] * 383


class MemoryStorageTest(unittest.TestCase):
    def setUp(self):
        self.key = f"smoke_{uuid4().hex}"
        self.enterContext(patch("nimbusdesk.memory.fact_vector", return_value=VECTOR))
        self.addCleanup(self.remove_test_memory)

    def remove_test_memory(self):
        with connect() as connection:
            connection.execute(
                """DELETE FROM assistant.memory_vectors WHERE fact_id IN (
                    SELECT fact_id FROM assistant.memory_facts WHERE memory_key = %s
                )""",
                (self.key,),
            )
            connection.execute("DELETE FROM assistant.memory_facts WHERE memory_key = %s", (self.key,))

    def lookup(self, identity):
        with connect() as connection:
            candidates = search_vector(connection, VECTOR, identity, limit=100, min_score=0.95)
        return [fact for fact in candidates if fact["memory_key"] == self.key]

    def test_versions_and_owners_are_checked_against_current_facts(self):
        first = remember(ALICE, self.key, "Linux")
        second = remember(ALICE, self.key, "macOS")
        self.assertEqual(first["fact_id"], second["fact_id"])
        self.assertEqual(second["version"], first["version"] + 1)

        with connect() as connection:
            store_vector(connection, first["fact_id"], first["version"], VECTOR)
        self.assertEqual([item["value"] for item in self.lookup(ALICE)], ["macOS"])
        self.assertEqual(self.lookup(OLGA), [])
        self.assertEqual(self.lookup(BORIS), [])
        self.assertIsNone(forget(OLGA, self.key))

        deleted = forget(ALICE, self.key)
        self.assertEqual(deleted["version"], second["version"] + 1)
        with connect() as connection:
            store_vector(connection, second["fact_id"], second["version"], VECTOR)
        self.assertEqual(self.lookup(ALICE), [])
        self.assertFalse(any(fact["memory_key"] == self.key for fact in list_facts(ALICE)))

    def test_rebuild_restores_active_vector_without_restoring_deleted_facts(self):
        first = remember(ALICE, self.key, "Linux")
        remember(BORIS, self.key, "Не возвращать эту заметку")
        removed = forget(BORIS, self.key)
        with connect() as connection:
            connection.execute("DELETE FROM assistant.memory_vectors WHERE fact_id = %s", (first["fact_id"],))
        self.assertEqual(self.lookup(ALICE), [])
        self.assertEqual(rebuild_index(fact_ids=[first["fact_id"], removed["fact_id"]]), 1)
        self.assertEqual([item["value"] for item in self.lookup(ALICE)], ["Linux"])
        with connect() as connection:
            row = connection.execute(
                "SELECT 1 FROM assistant.memory_vectors WHERE fact_id = %s", (removed["fact_id"],)
            ).fetchone()
        self.assertIsNone(row)


if __name__ == "__main__":
    unittest.main(verbosity=2)
