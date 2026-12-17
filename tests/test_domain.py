import unittest

from fastapi.testclient import TestClient

from nimbusdesk.domain import app


class DomainApiTests(unittest.TestCase):
    def test_requests_without_token_are_rejected(self):
        client = TestClient(app)
        for path in ("/account", "/services/upload", "/tickets/T100"):
            with self.subTest(path=path):
                response = client.get(path)
                self.assertEqual(response.status_code, 401)
                self.assertEqual(response.headers["WWW-Authenticate"], "Bearer")
