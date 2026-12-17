import os
from contextvars import ContextVar
from pathlib import Path

import psycopg
from psycopg.rows import dict_row

database_override = ContextVar("database_override", default=None)


def connect():
    return psycopg.connect(
        database_override.get() or os.environ["DATABASE_URL"], connect_timeout=3, row_factory=dict_row
    )


def migrate():
    schema = Path(__file__).with_name("schema.sql")
    with connect() as connection:
        connection.execute(schema.read_text(encoding="utf-8"))
