import os
import unittest
from secrets import token_urlsafe
from unittest.mock import patch

from fastapi.testclient import TestClient

from nimbusdesk.database import connect
from nimbusdesk.domain import USER_IDS, app
from nimbusdesk.seed import seed


class DomainSmokeTest(unittest.TestCase):
    def setUp(self):
        self.tokens = {user_id: token_urlsafe(32) for user_id in USER_IDS}
        token_env = {
            f"NIMBUS_TOKEN_{user_id.upper()}": token
            for user_id, token in self.tokens.items()
        }
        self.enterContext(patch.dict(os.environ, token_env))
        self.client = self.enterContext(TestClient(app))

    def get(self, user_id, path):
        return self.client.get(
            path, headers={"Authorization": f"Bearer {self.tokens[user_id]}"}
        )

    def test_second_seed_preserves_data(self):
        query = """SELECT
            (SELECT count(*) FROM domain.tickets) AS tickets,
            (SELECT count(*) FROM assistant.documents) AS documents"""
        with connect() as connection:
            before = connection.execute(query).fetchone()
        seed()
        with connect() as connection:
            self.assertEqual(connection.execute(query).fetchone(), before)

    def test_account_and_service_follow_identity(self):
        self.assertEqual(self.get("alice", "/account").json()["plan"], "Team")
        self.assertEqual(self.get("boris", "/account").json()["plan"], "Business")
        self.assertEqual(self.get("alice", "/services/upload").json()["incident_id"], "INC-17")
        self.assertEqual(self.get("boris", "/services/auth").json()["incident_id"], "INC-23")
        self.assertEqual(self.get("alice", "/services/invalid").status_code, 422)

    def test_ticket_access_requires_the_owner(self):
        self.assertEqual(self.get("alice", "/tickets/T100").status_code, 200)
        self.assertEqual(self.get("alice", "/tickets/T101").status_code, 404)
        self.assertEqual(self.get("olga", "/tickets/T101").status_code, 404)
        self.assertEqual(self.get("olga", "/tickets/T200").status_code, 404)
        self.assertEqual(self.get("boris", "/tickets/T200").status_code, 200)


if __name__ == "__main__":
    unittest.main(verbosity=2)
