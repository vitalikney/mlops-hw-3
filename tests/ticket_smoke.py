import json
import unittest
from secrets import token_urlsafe
from unittest.mock import patch

import httpx
from fastapi.testclient import TestClient

from nimbusdesk.app import app
from nimbusdesk.database import connect
from nimbusdesk.domain import app as domain_app

DRAFT = {
    "service_id": "upload",
    "subject": "Медленная загрузка",
    "description": "Файл report.csv загружается слишком долго.",
    "priority": "P2",
}


class TicketFlowTest(unittest.TestCase):
    def setUp(self):
        self.write_token = token_urlsafe()
        self.alice = token_urlsafe()
        self.boris = token_urlsafe()
        self.drop_responses = 0
        self.attempts = []
        self.enterContext(patch.dict("os.environ", {
            "NIMBUS_TOKEN_ALICE": self.alice,
            "NIMBUS_TOKEN_BORIS": self.boris,
            "DOMAIN_WRITE_TOKEN": self.write_token,
            "DOMAIN_URL": "http://domain",
            "OLLAMA_URL": "http://ollama",
        }))
        self.domain = TestClient(domain_app)
        self.enterContext(patch("nimbusdesk.app.make_client", self.make_client))
        self.client = TestClient(app, headers={"Authorization": f"Bearer {self.alice}"})
        response = self.client.post("/dialogues")
        self.assertEqual(response.status_code, 201)
        self.dialogue = response.json()["dialogue_id"]
        self.addCleanup(self.remove_test_records)

    def make_client(self):
        return httpx.AsyncClient(transport=httpx.MockTransport(self.respond))

    def respond(self, request):
        if request.url.host == "ollama":
            self.assertNotIn("X-Nimbus-Write-Token", request.headers)
            return httpx.Response(200, json={"message": {"content": json.dumps(DRAFT)}})
        response = self.domain.request(
            request.method, request.url.path, headers=request.headers, content=request.content
        )
        if request.method == "POST" and request.url.path == "/tickets":
            self.attempts.append(json.loads(request.content))
            if self.drop_responses and response.is_success:
                self.drop_responses -= 1
                raise httpx.RemoteProtocolError("Test: connection closed after commit")
        return httpx.Response(response.status_code, content=response.content)

    def remove_test_records(self):
        with connect() as connection:
            proposals = connection.execute(
                "SELECT proposal_id FROM assistant.ticket_proposals WHERE dialogue_id = %s",
                (self.dialogue,),
            ).fetchall()
            ids = [row["proposal_id"] for row in proposals]
            if ids:
                tickets = connection.execute(
                    """DELETE FROM domain.ticket_creations WHERE proposal_id = ANY(%s::uuid[])
                       RETURNING ticket_id""",
                    (ids,),
                ).fetchall()
                for ticket in tickets:
                    connection.execute("DELETE FROM domain.tickets WHERE ticket_id = %s", (ticket["ticket_id"],))
                connection.execute(
                    "DELETE FROM assistant.ticket_confirmations WHERE proposal_id = ANY(%s::uuid[])", (ids,)
                )
                connection.execute("DELETE FROM assistant.ticket_proposals WHERE dialogue_id = %s", (self.dialogue,))
            connection.execute("DELETE FROM assistant.turns WHERE dialogue_id = %s", (self.dialogue,))
            connection.execute("DELETE FROM assistant.dialogues WHERE dialogue_id = %s", (self.dialogue,))

    def latest(self):
        response = self.client.get(f"/dialogues/{self.dialogue}/proposal")
        self.assertEqual(response.status_code, 200)
        return response.json()

    def draft(self, changes=None):
        response = self.client.post(
            f"/dialogues/{self.dialogue}/proposals", json={**DRAFT, **(changes or {})},
        )
        self.assertEqual(response.status_code, 201)
        return response.json()

    def confirm(self, proposal, key, *, token=None):
        headers = {"Idempotency-Key": key}
        if token:
            headers["Authorization"] = f"Bearer {token}"
        return self.client.post(
            f"/dialogues/{self.dialogue}/proposals/{proposal['proposal_id']}/confirm", headers=headers,
        )

    def test_draft_and_conversational_yes_do_not_create_tickets(self):
        path = f"/dialogues/{self.dialogue}/messages"
        body = {"query": "Подготовь обращение: загрузка очень медленная."}
        headers = {"Idempotency-Key": "draft-message"}
        reply = self.client.post(path, json=body, headers=headers)
        self.assertIn("event: proposal", reply.text)
        draft = self.latest()
        self.assertEqual(draft["state"], "pending")
        self.assertEqual(draft["draft"]["description"], "загрузка очень медленная.")
        repeated = self.client.post(path, json=body, headers=headers)
        self.assertIn('"replayed": true', repeated.text)
        self.assertEqual(self.latest()["proposal_id"], draft["proposal_id"])
        reply = self.client.post(path, json={"query": "да"})
        self.assertIn("Подтверди отправку отдельно", reply.text)
        self.assertEqual(self.latest()["state"], "pending")
        self.assertEqual(self.attempts, [])

    def test_superseded_draft_and_cross_tenant_confirmation_are_rejected(self):
        previous = self.draft()
        current = self.draft({"description": "Проверить только report.csv."})
        self.assertNotEqual(previous["proposal_id"], current["proposal_id"])
        self.assertEqual(self.confirm(previous, "old-key").status_code, 409)
        self.assertEqual(self.confirm(current, "wrong-owner", token=self.boris).status_code, 404)
        self.assertEqual(self.attempts, [])

    def test_recovery_after_both_responses_are_lost(self):
        proposal = self.draft()
        self.drop_responses = 2
        self.assertEqual(self.confirm(proposal, "retry-key").status_code, 503)
        self.assertEqual(self.latest()["state"], "approved")
        recovered = self.confirm(proposal, "retry-key")
        self.assertEqual(recovered.status_code, 200)
        self.assertEqual(self.confirm(proposal, "retry-key").json(), recovered.json())
        self.assertEqual(len(self.attempts), 3)
        self.assertTrue(all(item == self.attempts[0] for item in self.attempts))
        with connect() as connection:
            rows = connection.execute(
                "SELECT ticket_id FROM domain.ticket_creations WHERE proposal_id = %s",
                (proposal["proposal_id"],),
            ).fetchall()
        self.assertEqual(rows, [recovered.json()])
        newer = self.draft()
        self.assertEqual(self.confirm(newer, "retry-key").status_code, 409)
        self.assertEqual(len(self.attempts), 3)

    def test_domain_requires_internal_token_and_verifies_p1(self):
        proposal = self.draft({"priority": "P1"})
        response = self.domain.post(
            "/tickets", headers={"Authorization": f"Bearer {self.alice}"},
            json={"proposal_id": proposal["proposal_id"], "draft": proposal["draft"]},
        )
        self.assertEqual(response.status_code, 403)
        self.assertEqual(self.confirm(proposal, "p1").status_code, 409)
        self.assertIsNone(self.latest()["ticket_id"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
