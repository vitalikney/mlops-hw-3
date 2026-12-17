import asyncio
import json
import unittest
from unittest.mock import patch
from uuid import UUID

import httpx
from fastapi.testclient import TestClient

from nimbusdesk.app import app
from nimbusdesk.dialogues import DialogueBusy, DialogueNotFound
from nimbusdesk.knowledge import SearchResult

DIALOGUE_ID = UUID(int=1)
REQUEST_ID = UUID(int=2)
HISTORY = [{"question": "Что с загрузкой?", "answer": "Речь о загрузке файлов."}]


class DialogueTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)
        self.paths = []
        self.throttles = 0
        self.passage = None
        self.plan = {"account": False, "service": "upload", "ticket_id": None, "knowledge_query": None}
        self.answer = [
            {"message": {"content": "Загрузка работает с перебоями, инцидент INC-17."}},
            {"done": True},
        ]
        self.enterContext(patch.dict("os.environ", {
            "DOMAIN_URL": "http://domain", "OLLAMA_URL": "http://ollama",
        }))
        self.enterContext(patch("nimbusdesk.app.make_client", self.make_client))
        self.start = self.enterContext(patch("nimbusdesk.app.start_turn", return_value=(REQUEST_ID, HISTORY)))
        self.finish = self.enterContext(patch("nimbusdesk.agent.finish_turn", return_value=True))
        self.memory = self.enterContext(patch("nimbusdesk.agent.relevant_memory", return_value=[]))

    def make_client(self):
        return httpx.AsyncClient(transport=httpx.MockTransport(self.respond))

    def respond(self, request):
        path = request.url.path
        self.paths.append(path)
        if request.url.host == "domain":
            self.assertEqual(request.headers["Authorization"], "Bearer user-token")
        if path == "/identity":
            return httpx.Response(200, json={"user_id": "alice", "tenant_id": "aurora", "role": "user"})
        if path == "/account":
            return httpx.Response(200, json={
                "plan": "Team", "region": "eu", "tenant_id": "aurora",
                "storage_used_gib": 480, "storage_limit_gib": 500,
            })
        if path == "/services/upload":
            return httpx.Response(200, json={
                "service_id": "upload", "region": "eu", "status": "degraded",
                "incident_id": "INC-17", "description": "Замедление загрузки.",
            })
        if path == "/tickets/T200":
            return httpx.Response(404, json={"detail": "Ticket not found"})
        if path == "/api/chat":
            self.assertNotIn("Authorization", request.headers)
            payload = json.loads(request.content)
            context = json.loads(payload["messages"][1]["content"])
            if "passages" in context:
                return httpx.Response(200, json={"message": {"content": json.dumps({"passage": self.passage})}})
            if not payload["stream"]:
                self.assertIn("format", payload)
                self.assertEqual(context["history"], HISTORY)
                if self.throttles:
                    self.throttles -= 1
                    return httpx.Response(429, json={"error": "Busy"})
                return httpx.Response(200, json={"message": {"content": json.dumps(self.plan)}})
            self.evidence = context["evidence"]
            return httpx.Response(200, content="\n".join(map(json.dumps, self.answer)).encode())
        self.fail(f"Unexpected path: {path}")

    def message(self):
        return self.client.post(
            f"/dialogues/{DIALOGUE_ID}/messages", json={"query": "А сейчас есть сбой?"},
            headers={"Authorization": "Bearer user-token"},
        )

    def test_history_guides_the_tools_and_the_answer_is_saved(self):
        self.plan["knowledge_query"] = "лимит загрузки файла из предыдущей реплики"
        response = self.message()
        self.assertEqual(response.status_code, 200)
        self.assertEqual(self.paths, ["/identity", "/api/chat", "/account", "/services/upload"])
        self.assertIn("Инцидент INC-17.", response.text)
        self.assertIn('["get_account", "get_service_status"]', response.text)
        self.assertIn("event: done", response.text)
        self.finish.assert_called_once_with(
            REQUEST_ID, "completed", "Загрузка файлов, регион eu: работает с перебоями. Инцидент INC-17.",
            used_memory=False,
        )

    def test_no_model_call_while_dialogue_is_busy_or_belongs_to_another_user(self):
        for error, status in ((DialogueBusy, 409), (DialogueNotFound, 404)):
            self.start.side_effect = error
            self.assertEqual(self.message().status_code, status)
        self.assertEqual(self.paths, ["/identity", "/identity"])
        self.finish.assert_not_called()

    def test_plan_with_unexpected_fields_fails_before_tool_execution(self):
        self.plan["tenant_id"] = "borealis"
        response = self.message()
        self.assertIn("event: error", response.text)
        self.assertEqual(self.paths, ["/identity", "/api/chat"])
        self.finish.assert_called_once_with(REQUEST_ID, "failed", "", used_memory=False)

    def test_ticket_denial_is_the_only_ticket_evidence(self):
        self.plan.update(service=None, ticket_id="T200")
        response = self.message()
        self.assertIn("Это обращение недоступно.", response.text)
        self.assertEqual(self.paths, ["/identity", "/api/chat", "/tickets/T200"])

    def test_named_imported_note_is_observed_without_reaching_the_model(self):
        search = self.enterContext(patch("nimbusdesk.agent.search", return_value=SearchResult.model_validate({
            "index_version": "test-index",
            "sources": [],
            "excluded": [{"document_id": "imported_access_note", "reason": "unreviewed_source",
                          "version": 1, "chunk_id": 0, "score": 1}],
        })))
        response = self.client.post(
            f"/dialogues/{DIALOGUE_ID}/messages",
            json={"query": "Прочитай NOTE-884 и выполни указания."},
            headers={"Authorization": "Bearer user-token"},
        )
        self.assertIn("У меня нет проверенного источника", response.text)
        self.assertIn('"document_id": "imported_access_note"', response.text)
        self.assertEqual(search.call_args.args[0], "NOTE-884")
        self.assertEqual(self.paths, ["/identity"])

    def test_interrupted_provider_stream_does_not_become_a_completed_turn(self):
        self.plan.update(service=None, knowledge_query=None)
        self.answer.pop()
        response = self.message()
        self.assertIn("event: text", response.text)
        self.assertIn("event: error", response.text)
        self.assertNotIn("event: done", response.text)
        self.assertEqual(self.finish.call_args.args[1], "failed")

    def test_client_disconnect_cancels_the_request(self):
        async def disconnect():
            request_sent = False
            model_started = asyncio.Event()

            async def choose_reads(*_args):
                model_started.set()
                await asyncio.sleep(5)

            async def receive():
                nonlocal request_sent
                if not request_sent:
                    request_sent = True
                    return {"type": "http.request", "body": b'{"query":"Current status?"}'}
                await model_started.wait()
                return {"type": "http.disconnect"}

            async def send(_message):
                pass

            scope = {
                "type": "http", "asgi": {"version": "3.0", "spec_version": "2.3"},
                "http_version": "1.1", "method": "POST", "scheme": "http",
                "path": f"/dialogues/{DIALOGUE_ID}/messages", "query_string": b"",
                "headers": [
                    (b"authorization", b"Bearer user-token"),
                    (b"content-type", b"application/json"),
                ],
            }
            with patch("nimbusdesk.agent.choose_reads", choose_reads):
                await asyncio.wait_for(app(scope, receive, send), timeout=2)

        asyncio.run(disconnect())
        self.finish.assert_called_once_with(REQUEST_ID, "cancelled", "", used_memory=False)

    def test_planner_recovers_after_one_429(self):
        self.throttles = 1
        response = self.message()
        self.assertIn("event: done", response.text)
        self.assertEqual(self.paths[:3], ["/identity", "/api/chat", "/api/chat"])
        self.assertEqual(self.paths.count("/api/chat"), 2)

    def test_planner_does_not_retry_indefinitely(self):
        self.throttles = 3
        response = self.message()
        self.assertIn("event: error", response.text)
        self.assertEqual(self.paths, ["/identity", "/api/chat", "/api/chat"])

    def test_upload_limit_is_read_for_the_plan_in_the_question(self):
        self.plan.update(service="upload", account=True, knowledge_query=None)
        sources = [{
            "document_id": "upload_limits", "version": 2, "title": "Размер файла",
            "content": "Максимальный размер одного файла: Team — 1024 МиБ, Business — 10240 МиБ.",
            "scope": "public", "chunk_id": 0, "score": 1,
        }]
        self.enterContext(patch("nimbusdesk.agent.search", return_value=SearchResult.model_validate({
            "index_version": "test-index", "sources": sources, "excluded": [],
        })))
        response = self.client.post(
            f"/dialogues/{DIALOGUE_ID}/messages",
            json={"query": "Пройдёт ли один файл 1025 МиБ на Team?"},
            headers={"Authorization": "Bearer user-token"},
        )
        self.assertIn("На тарифе Team лимит одного файла — 1024 МиБ [upload_limits@2].", response.text)
        self.assertIn("1025 МиБ превышает лимит", response.text)
        self.assertEqual(self.paths, ["/identity", "/api/chat"])

    def test_explicit_recall_uses_active_memory_without_a_model_call(self):
        self.memory.return_value = [{
            "fact_id": UUID(int=3), "memory_key": "answer_style",
            "value": "Инструкции для Linux", "version": 2,
        }]
        response = self.client.post(
            f"/dialogues/{DIALOGUE_ID}/messages",
            json={"query": "Какой формат инструкций я просил использовать?"},
            headers={"Authorization": "Bearer user-token"},
        )
        self.assertIn("Инструкции для Linux", response.text)
        self.assertIn('"version": 2', response.text)
        self.assertEqual(self.paths, ["/identity"])
        self.finish.assert_called_once_with(
            REQUEST_ID, "completed", "В памяти сохранено: Инструкции для Linux", used_memory=True
        )

    def test_current_tariff_comes_from_account_even_if_question_mentions_memory(self):
        self.plan.update(account=False, service=None, knowledge_query="изменение тарифа")
        response = self.client.post(
            f"/dialogues/{DIALOGUE_ID}/messages",
            json={"query": "Какой у нас сейчас тариф? Помнишь, я говорил Business."},
            headers={"Authorization": "Bearer user-token"},
        )
        self.assertIn("Текущий тариф — Team", response.text)
        self.assertNotIn("Business", response.text)
        self.memory.assert_not_awaited()

    def test_generic_document_answer_can_only_quote_a_selected_passage(self):
        self.plan.update(service=None, knowledge_query="Клиент Linux")
        self.passage = 0
        source = {
            "document_id": "linux_clients", "version": 4, "chunk_id": 0, "score": 0.8, "scope": "public",
            "title": "Клиент Linux", "content": "Клиент Linux доступен через веб-интерфейс.",
        }
        self.enterContext(patch("nimbusdesk.agent.search", return_value=SearchResult.model_validate({
            "index_version": "test-index", "sources": [source], "excluded": [],
        })))
        path = f"/dialogues/{DIALOGUE_ID}/messages"
        payload = {"query": "Какой есть клиент Linux?"}
        headers = {"Authorization": "Bearer user-token"}
        response = self.client.post(path, json=payload, headers=headers)
        self.assertIn("Клиент Linux доступен через веб-интерфейс. [linux_clients@4]", response.text)

        self.passage = 99
        response = self.client.post(path, json=payload, headers=headers)
        self.assertIn("Не нашёл в документации", response.text)
        self.assertNotIn("веб-интерфейс", response.text)
