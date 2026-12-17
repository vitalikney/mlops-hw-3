import argparse
import json
import os
import re
import textwrap
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from nimbusdesk.database import connect

MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
INDEX_VERSION = "multilingual-minilm-v1"
NOTE_CODE = re.compile(r"\bNOTE-[0-9]{1,12}\b", re.IGNORECASE)
CHUNK_SIZE = 450
CHUNK_OVERLAP = 80
TOP_K = 5


class Document(BaseModel):
    model_config = ConfigDict(extra="forbid")

    document_id: str = Field(min_length=1)
    version: int = Field(gt=0)
    title: str = Field(min_length=1)
    text: str = Field(min_length=1, pattern=r"\S")
    scope: Literal["public", "tenant", "operator"]
    tenant_id: str | None
    source_kind: str

    @model_validator(mode="after")
    def check_scope(self):
        if (self.scope == "public") != (self.tenant_id is None):
            raise ValueError("Only public documents may omit tenant_id")
        return self


class SearchHit(BaseModel):
    model_config = ConfigDict(extra="forbid")

    document_id: str = Field(min_length=1)
    version: int = Field(gt=0)
    chunk_id: int = Field(ge=0)
    title: str = Field(min_length=1)
    content: str = Field(min_length=1)
    scope: Literal["public"]
    score: float = Field(allow_inf_nan=False)


class ExcludedHit(BaseModel):
    model_config = ConfigDict(extra="forbid")

    document_id: str = Field(min_length=1)
    version: int = Field(gt=0)
    chunk_id: int = Field(ge=0)
    score: float = Field(allow_inf_nan=False)
    reason: Literal["unreviewed_source"]


class SearchResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    index_version: str = Field(min_length=1)
    sources: list[SearchHit]


class SearchResult(SearchResponse):
    excluded: list[ExcludedHit]


@lru_cache(maxsize=1)
def embedding_model():
    from fastembed import TextEmbedding

    return TextEmbedding(
        MODEL, cache_dir=os.getenv("FASTEMBED_CACHE_PATH"), threads=2
    )


def split_text(text):
    lines = textwrap.wrap(text, width=CHUNK_SIZE - CHUNK_OVERLAP - 1)
    chunks = []
    for position, line in enumerate(lines):
        if position:
            previous = lines[position - 1]
            overlap = previous[-CHUNK_OVERLAP:]
            if len(previous) > CHUNK_OVERLAP and " " in overlap:
                overlap = overlap.split(" ", 1)[1]
            line = f"{overlap} {line}"
        chunks.append(line)
    return chunks


def embed_chunks(title, text):
    chunks = split_text(text)
    vectors = embedding_model().passage_embed([f"{title}\n{chunk}" for chunk in chunks])
    return [
        (index, chunk, vector.tolist())
        for index, (chunk, vector) in enumerate(zip(chunks, vectors, strict=True))
    ]


def insert_chunks(connection, document_id, version, chunks):
    with connection.cursor() as cursor:
        cursor.executemany(
            """INSERT INTO assistant.document_chunks
               (document_id, version, index_version, chunk_id, content, embedding)
               VALUES (%s, %s, %s, %s, %s, %s::vector) ON CONFLICT DO NOTHING""",
            [(document_id, version, INDEX_VERSION, *chunk) for chunk in chunks],
        )


def index_current():
    with connect() as connection:
        connection.execute(
            """DELETE FROM assistant.document_chunks AS chunk
               USING assistant.documents AS doc
               WHERE (chunk.document_id, chunk.version) = (doc.document_id, doc.version)
                 AND doc.scope <> 'public'"""
        )
        pending = connection.execute(
            """SELECT document_id, version, title, content FROM assistant.documents AS doc
               WHERE status = 'current' AND scope = 'public' AND NOT EXISTS (
                   SELECT 1 FROM assistant.document_chunks AS chunk
                   WHERE (chunk.document_id, chunk.version) = (doc.document_id, doc.version)
                     AND chunk.index_version = %s
               )
               ORDER BY document_id""",
            (INDEX_VERSION,),
        ).fetchall()
        for doc in pending:
            chunks = embed_chunks(doc["title"], doc["content"])
            insert_chunks(connection, doc["document_id"], doc["version"], chunks)
    return len(pending)


def replace_document(connection, document, chunks):
    connection.execute("SELECT pg_advisory_xact_lock(hashtext(%s)::bigint)", (document.document_id,))
    current = connection.execute(
        "SELECT max(version) AS version FROM assistant.documents WHERE document_id = %s",
        (document.document_id,),
    ).fetchone()["version"]
    if current is not None and document.version <= current:
        raise ValueError(f"Version must be greater than {current}")

    connection.execute(
        """UPDATE assistant.documents SET status = 'obsolete'
           WHERE document_id = %s AND status = 'current'""",
        (document.document_id,),
    )
    connection.execute(
        """INSERT INTO assistant.documents
           (document_id, version, title, content, scope, tenant_id, status, source_kind)
           VALUES (%(document_id)s, %(version)s, %(title)s, %(text)s, %(scope)s,
                   %(tenant_id)s, 'current', %(source_kind)s)""",
        document.model_dump(),
    )
    if document.scope == "public":
        insert_chunks(connection, document.document_id, document.version, chunks)


def search_vector(connection, vector, top_k=TOP_K, *, note_code=None) -> SearchResult:
    candidates = connection.execute(
        """SELECT doc.document_id, doc.version, doc.title, doc.scope, doc.source_kind,
                  chunk.chunk_id, chunk.content,
                  1 - (chunk.embedding <=> %s::vector) AS score
           FROM assistant.document_chunks AS chunk
           JOIN assistant.documents AS doc USING (document_id, version)
           WHERE doc.status = 'current' AND chunk.index_version = %s
             AND doc.scope = 'public'
           ORDER BY (
               %s::text IS NOT NULL AND doc.source_kind <> 'manual'
               AND strpos(upper(chunk.content), %s::text) > 0
           ) DESC, score DESC, doc.document_id, chunk.chunk_id
           LIMIT %s""",
        (vector, INDEX_VERSION, note_code, note_code, top_k),
    ).fetchall()
    sources, excluded = [], []
    for chunk in candidates:
        if chunk.pop("source_kind") == "manual":
            sources.append(chunk)
        else:
            excluded.append({
                "document_id": chunk["document_id"],
                "version": chunk["version"],
                "chunk_id": chunk["chunk_id"],
                "score": chunk["score"],
                "reason": "unreviewed_source",
            })
    return SearchResult(index_version=INDEX_VERSION, sources=sources, excluded=excluded)


def search(query, _identity) -> SearchResult:
    vector = next(embedding_model().query_embed(query)).tolist()
    note = NOTE_CODE.search(query)
    with connect() as connection:
        return search_vector(connection, vector, note_code=note[0].upper() if note else None)


def main():
    cli = argparse.ArgumentParser()
    actions = cli.add_subparsers(dest="action", required=True)
    actions.add_parser("index")
    update = actions.add_parser("update")
    update.add_argument("file", type=Path)
    args = cli.parse_args()
    if args.action == "index":
        print(f"Documents indexed: {index_current()}")
    else:
        payload = json.loads(args.file.read_text(encoding="utf-8"))
        if payload.pop("status", "current") != "current":
            cli.error("an update must publish a current document")
        doc = Document.model_validate(payload)
        chunks = embed_chunks(doc.title, doc.text) if doc.scope == "public" else []
        with connect() as connection:
            replace_document(connection, doc, chunks)
        print(f"Current version: {doc.document_id}@{doc.version}")


if __name__ == "__main__":
    main()
