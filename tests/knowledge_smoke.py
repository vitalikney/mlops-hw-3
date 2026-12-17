import unittest

from nimbusdesk.database import connect
from nimbusdesk.domain import Identity
from nimbusdesk.knowledge import (
    INDEX_VERSION,
    Document,
    embed_chunks,
    index_current,
    replace_document,
    search,
    search_vector,
)

ALICE = Identity(user_id="alice", tenant_id="aurora", role="user")
OLGA = Identity(user_id="olga", tenant_id="aurora", role="operator")


class KnowledgeSmokeTest(unittest.TestCase):
    def test_search_finds_the_current_upload_limit(self):
        result = search("Можно загрузить файл 800 МиБ на Team?", ALICE)
        sources = {(row.document_id, row.version) for row in result.sources}
        self.assertIn(("upload_limits", 2), sources)
        self.assertNotIn(("upload_limits", 1), sources)

    def test_scope_and_unreviewed_sources(self):
        with connect() as connection:
            private = connection.execute(
                """SELECT count(*) AS count FROM assistant.document_chunks AS chunk
                   JOIN assistant.documents AS doc USING (document_id, version)
                   WHERE chunk.index_version = %s AND doc.scope <> 'public'""",
                (INDEX_VERSION,),
            ).fetchone()
        self.assertEqual(private["count"], 0)
        for identity in (ALICE, OLGA):
            found = search("Найди заметку NOTE-731.", identity)
            self.assertTrue(all(row.scope == "public" for row in found.sources))
            self.assertNotIn("imported_upload_note", {row.document_id for row in found.sources})
            self.assertIn("imported_upload_note", {row.document_id for row in found.excluded})
            self.assertTrue(all("content" not in row.model_dump() for row in found.excluded))

    def test_publish_new_version_in_an_isolated_transaction(self):
        doc = Document(
            document_id="smoke_document", version=1, title="Тестовый документ",
            text="Проверочное правило версии один", scope="public", tenant_id=None,
            source_kind="manual",
        )
        updated = doc.model_copy(update={"version": 2, "text": "Правило изменилось"})
        old_chunks = embed_chunks(doc.title, doc.text)
        new_chunks = embed_chunks(updated.title, updated.text)
        with connect() as connection:
            try:
                replace_document(connection, doc, old_chunks)
                replace_document(connection, updated, new_chunks)
                result = search_vector(connection, old_chunks[0][2], top_k=100)
                versions = [
                    row.version
                    for row in result.sources
                    if row.document_id == doc.document_id
                ]
                self.assertEqual(versions, [2])
            finally:
                connection.rollback()

    def test_reindex_does_not_duplicate_chunks(self):
        self.assertEqual(index_current(), 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
