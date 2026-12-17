import unittest

from fastapi.testclient import TestClient
from pydantic import ValidationError

from nimbusdesk.app import app
from nimbusdesk.knowledge import SearchHit, SearchResponse
from nimbusdesk.knowledge import CHUNK_SIZE, split_text


class KnowledgeTests(unittest.TestCase):
    def test_search_contract_only_accepts_public_finite_results(self):
        fields = {
            "document_id": "limits", "version": 2, "chunk_id": 0, "title": "Лимиты",
            "content": "Описание", "scope": "public", "score": 0.5,
        }
        self.assertEqual(SearchHit.model_validate(fields).version, 2)
        for invalid in ({"scope": "operator"}, {"score": float("nan")}, {"version": 0}):
            with self.assertRaises(ValidationError):
                SearchHit.model_validate({**fields, **invalid})
        schema = app.openapi()["paths"]["/knowledge/search"]["post"]["responses"]["200"]
        self.assertTrue(schema["content"]["application/json"]["schema"]["$ref"].endswith(SearchResponse.__name__))
    def test_chunks_are_bounded_and_overlap(self):
        text = " ".join(f"word{i}" for i in range(170))
        chunks = split_text(text)
        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(len(chunk) <= CHUNK_SIZE for chunk in chunks))
        self.assertIn(chunks[0].split()[-1], chunks[1].split()[:15])

    def test_search_requires_authentication(self):
        response = TestClient(app).post("/knowledge/search", json={"query": "Лимит"})
        self.assertEqual(response.status_code, 401)

    def test_search_has_no_client_identity_fields(self):
        response = TestClient(app).post(
            "/knowledge/search", json={"query": "Лимит", "tenant_id": "borealis"}
        )
        self.assertEqual(response.status_code, 422)
