"""Optional MLflow tracking helpers (diarization train/infer + agent traces).

Not required for the Django web MVP. Used when running the local ML pipeline
with clustering artifacts under ``mlruns/`` and ``db/mlflow.db`` (gitignored).
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

import mlflow
from mlflow.tracking import MlflowClient

from src.config import BASE_DIR, MLFLOW_ARTIFACT_ROOT, MLFLOW_CONFIG

logger = logging.getLogger(__name__)


def ensure_project_cwd() -> Path:
    """Set process CWD to project root so relative MLflow paths stay stable."""
    os.chdir(BASE_DIR)
    return BASE_DIR


def experiment_artifact_dir(
    experiment_name: str,
    artifact_root: Path | None = None,
) -> Path:
    root = artifact_root or MLFLOW_ARTIFACT_ROOT
    return (root / experiment_name).resolve()


def _normalize_artifact_path(artifact_location: str) -> Path:
    if artifact_location.startswith("file://"):
        return Path(artifact_location.removeprefix("file://")).resolve()
    return Path(artifact_location).resolve()


def _is_under_root(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


def setup_mlflow_experiment(
    experiment_name: str,
    *,
    tracking_uri: str | None = None,
    artifact_root: Path | None = None,
) -> str:
    """
    Configure MLflow tracking and bind the experiment to ``artifact_root/<name>``.

    Existing experiments are reused as-is. A warning is logged when their
    artifact store lies outside ``artifact_root`` (legacy layouts).
    """
    ensure_project_cwd()
    tracking_uri = tracking_uri or MLFLOW_CONFIG["tracking_uri"]
    artifact_root = artifact_root or MLFLOW_ARTIFACT_ROOT
    artifact_root.mkdir(parents=True, exist_ok=True)

    expected_dir = experiment_artifact_dir(experiment_name, artifact_root)

    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient(tracking_uri=tracking_uri)

    exp = client.get_experiment_by_name(experiment_name)
    if exp is None:
        client.create_experiment(
            experiment_name,
            artifact_location=str(expected_dir),
        )
        logger.info(
            "Created MLflow experiment %r with artifact_location=%s",
            experiment_name,
            expected_dir.as_uri(),
        )
    else:
        current = _normalize_artifact_path(exp.artifact_location)
        if not _is_under_root(current, artifact_root):
            logger.warning(
                "MLflow experiment %r uses legacy artifact_location=%s "
                "(expected under %s). Old runs stay in place.",
                experiment_name,
                exp.artifact_location,
                artifact_root,
            )

    mlflow.set_experiment(experiment_name)
    return experiment_name
