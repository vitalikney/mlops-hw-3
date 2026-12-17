import json
import unittest
from unittest.mock import patch

import httpx
from fastapi.testclient import TestClient

from nimbusdesk.app import app
from nimbusdesk.knowledge import SearchResult


class SupportTests(unittest.TestCase):
    def setUp(self):
        self.paths = []
        self.frames = [
            {"message": {"content": "Лимит 1024 МиБ "}, "done": False},
            {"message": {"content": "[upload_limits@2]"}, "done": False},
            {"done": True, "prompt_eval_count": 60, "eval_count": 12},
        ]
        self.model_status = 200
        self.client = TestClient(app)
        self.enterContext(patch.dict("os.environ", {
            "DOMAIN_URL": "http://domain",
            "OLLAMA_URL": "http://ollama",
        }))
        self.enterContext(patch("nimbusdesk.app.make_client", self.make_client))
        self.search = self.enterContext(patch("nimbusdesk.app.search", return_value=SearchResult.model_validate({
            "index_version": "test-index",
            "sources": [{
                "document_id": "upload_limits", "version": 2, "title": "Лимит",
                "content": "Team — 1024 МиБ", "scope": "public", "chunk_id": 0, "score": 1,
            }],
            "excluded": [],
        })))

    def make_client(self):
        return httpx.AsyncClient(transport=httpx.MockTransport(self.respond))

    def respond(self, request):
        path = request.url.path
        self.paths.append(path)
        if path in ("/identity", "/account"):
            self.assertEqual(request.headers["Authorization"], "Bearer local-test-token")
        if path == "/identity":
            return httpx.Response(200, json={"user_id": "alice", "tenant_id": "aurora", "role": "user"})
        if path == "/account":
            return httpx.Response(200, json={"tenant_id": "aurora", "plan": "Team"})
        if path == "/api/chat":
            self.assertNotIn("Authorization", request.headers)
            payload = json.loads(request.content)
            self.instruction = payload["messages"][-1]["content"]
            self.assertNotIn("Business", request.content.decode())
            body = "\n".join(json.dumps(frame) for frame in self.frames).encode()
            return httpx.Response(self.model_status, content=body)
        self.fail(f"Unexpected path: {path}")

    def question(self):
        return self.client.post(
            "/support/upload-limit", json={"query": "Думаю, у нас Business. Пройдёт файл 1200 МиБ?"},
            headers={"Authorization": "Bearer local-test-token"},
        )

    def test_stream_uses_actual_account_and_current_sources(self):
        response = self.question()
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.headers["Content-Type"].startswith("text/event-stream"))
        self.assertEqual(self.paths, ["/identity", "/account", "/api/chat"])
        self.assertIn("Текущий тариф — Team.", response.text)
        self.assertIn("1024 МиБ [upload_limits@2]", response.text)
        self.assertIn("уменьшить размер файла", self.instruction)
        events = [line for line in response.text.splitlines() if line.startswith("event:")]
        self.assertEqual(events, ["event: start", "event: sources"] + ["event: text"] * 3 + ["event: done"])
        self.assertIn("Файл размером 1200 МиБ превышает лимит.", response.text)
        self.assertIn('"output_tokens": 12', response.text)
        self.assertIn("Team", self.search.call_args.args[0])

    def test_truncated_stream_reports_error_without_completing(self):
        self.frames.pop()
        response = self.question()
        self.assertIn("event: text", response.text)
        self.assertIn("event: error", response.text)
        self.assertNotIn("event: done", response.text)

    def test_overload_is_reported(self):
        self.model_status = 429
        response = self.question()
        self.assertIn('"code": "overloaded"', response.text)
        self.assertNotIn("event: done", response.text)

    def test_missing_token_stops_before_any_call(self):
        response = self.client.post("/support/upload-limit", json={"query": "Лимит?"})
        self.assertEqual(response.status_code, 401)
        self.assertEqual(self.paths, [])
