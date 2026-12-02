from django.apps import AppConfig
from django.db.backends.signals import connection_created


def _register_pgvector(sender, connection, **kwargs) -> None:
    if connection.vendor != "postgresql":
        return
    try:
        from pgvector.psycopg2 import register_vector
    except ImportError:
        return
    raw = getattr(connection, "connection", None)
    if raw is None:
        return
    try:
        register_vector(raw)
    except Exception:  # noqa: BLE001 - extension may be missing during migrate
        return


class AnalysisConfig(AppConfig):
    default_auto_field = 'django.db.models.BigAutoField'
    name = 'apps.analysis'

    def ready(self) -> None:
        connection_created.connect(_register_pgvector, dispatch_uid="analysis.pgvector")
        from apps.analysis import checks as _checks  # noqa: F401
