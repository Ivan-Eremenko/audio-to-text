"""PostgreSQL pgvector column that refuses writes on non-Postgres backends."""

from __future__ import annotations

from django.db import models
from pgvector.django import VectorField


class SqliteSafeVectorField(VectorField):
    """Store `vector(N)` on PostgreSQL. SQLite gets a dummy text column.

    Application code must not persist embeddings outside PostgreSQL/pgvector.
    """

    def db_type(self, connection):
        if connection.vendor != "postgresql":
            return "text"
        return super().db_type(connection)

    def get_db_prep_save(self, value, connection):
        if value is None:
            return None
        if connection.vendor != "postgresql":
            raise ValueError(
                "Embeddings can only be stored on PostgreSQL with pgvector"
            )
        return super().get_db_prep_save(value, connection)
