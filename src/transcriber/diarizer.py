import json
import pickle
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import hdbscan
import librosa
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
import umap
from sklearn.metrics import (
    adjusted_rand_score,
    completeness_score,
    homogeneity_score,
    normalized_mutual_info_score,
    v_measure_score,
)
from sklearn.mixture import GaussianMixture

from src.config import CLUSTERING_CONFIG, DIARIZATION_CONFIG, MLFLOW_CONFIG
from src.mlflow_tracking import setup_mlflow_experiment
from src.transcriber.diarization_policy import (
    DiarizationPolicyError,
    build_artifact_provenance,
    check_artifact_provenance,
    check_run_name_matches_audio,
    compute_audio_fingerprint,
    raise_if_quality_gates_fail,
    require_explicit_infer_run_id,
    speaker_label_shares,
)


@dataclass
class EmbeddingWindow:
    start: float
    end: float
    source_segment_ids: list[int]


@dataclass
class PredictionRecord:
    source_segment_ids: list[int]
    probabilities: np.ndarray
    top_cluster: int
    top_prob: float
    second_cluster: int
    second_prob: float
    was_hdbscan_noise: bool


class EmbeddingExtractor:
    def __init__(self, model_id: str, sample_rate: int = 16_000):
        self.model_id = model_id
        self.sample_rate = sample_rate
        self._model = None

    def _ensure_model(self) -> None:
        if self._model is not None:
            return

        try:
            from speechbrain.inference.speaker import EncoderClassifier
        except ImportError as exc:
            raise RuntimeError(
                "SpeechBrain is not available in environment. Install speechbrain and torch."
            ) from exc

        self._model = EncoderClassifier.from_hparams(source=self.model_id)

    def extract(self, samples: np.ndarray) -> np.ndarray:
        self._ensure_model()

        if samples.ndim != 1:
            samples = np.asarray(samples).reshape(-1)
        samples = samples.astype(np.float32)

        try:
            import torch
        except ImportError as exc:
            raise RuntimeError("Torch is not installed but required by SpeechBrain.") from exc

        with torch.no_grad():
            tensor = torch.from_numpy(samples).unsqueeze(0)
            embedding = self._model.encode_batch(tensor).squeeze().cpu().numpy()

        norm = np.linalg.norm(embedding)
        if norm > 0:
            embedding = embedding / norm
        return embedding.astype(np.float32)


class SegmentPreprocessor:
    def __init__(
        self,
        min_segment_duration_s: float,
        long_segment_window_s: float,
        long_segment_hop_s: float,
        max_windows_per_segment: int,
    ):
        self.min_segment_duration_s = min_segment_duration_s
        self.long_segment_window_s = long_segment_window_s
        self.long_segment_hop_s = long_segment_hop_s
        self.max_windows_per_segment = max_windows_per_segment

    @staticmethod
    def _duration(seg: dict) -> float:
        return float(seg["end"]) - float(seg["start"])

    def _merge_short_segments(self, segments: list[dict]) -> list[list[dict]]:
        groups: list[list[dict]] = [[seg] for seg in segments]
        if len(groups) <= 1:
            return groups

        while True:
            short_idx = -1
            for idx, group in enumerate(groups):
                start = float(group[0]["start"])
                end = float(group[-1]["end"])
                if end - start < self.min_segment_duration_s:
                    short_idx = idx
                    break

            if short_idx == -1 or len(groups) == 1:
                break

            if short_idx == 0:
                groups[1] = groups[0] + groups[1]
                del groups[0]
            elif short_idx == len(groups) - 1:
                groups[-2] = groups[-2] + groups[-1]
                del groups[-1]
            else:
                prev_group = groups[short_idx - 1]
                next_group = groups[short_idx + 1]
                short_group = groups[short_idx]

                prev_gap = float(short_group[0]["start"]) - float(prev_group[-1]["end"])
                next_gap = float(next_group[0]["start"]) - float(short_group[-1]["end"])
                if prev_gap <= next_gap:
                    groups[short_idx - 1] = prev_group + short_group
                    del groups[short_idx]
                else:
                    groups[short_idx + 1] = short_group + next_group
                    del groups[short_idx]

        return groups

    def build_windows(self, segments: list[dict]) -> list[EmbeddingWindow]:
        merged_groups = self._merge_short_segments(segments)
        windows: list[EmbeddingWindow] = []

        for group in merged_groups:
            start = float(group[0]["start"])
            end = float(group[-1]["end"])
            source_ids = [int(seg["id"]) for seg in group]
            duration = max(0.0, end - start)

            if duration <= self.long_segment_window_s:
                windows.append(
                    EmbeddingWindow(start=start, end=end, source_segment_ids=source_ids)
                )
                continue

            step = max(0.1, self.long_segment_hop_s)
            n_steps = int(np.floor((duration - self.long_segment_window_s) / step)) + 1
            n_steps = max(1, min(n_steps, self.max_windows_per_segment))
            for idx in range(n_steps):
                win_start = start + idx * step
                win_end = min(win_start + self.long_segment_window_s, end)
                if win_end - win_start < 0.2:
                    continue
                windows.append(
                    EmbeddingWindow(
                        start=win_start,
                        end=win_end,
                        source_segment_ids=source_ids,
                    )
                )

        return windows


class SpeakerClusteringTrainer:
    def __init__(
        self,
        umap_cfg: dict[str, Any],
        hdbscan_cfg: dict[str, Any],
        gmm_cfg: dict[str, Any],
        low_conf_threshold: float,
    ):
        self.umap_cfg = umap_cfg
        self.hdbscan_cfg = hdbscan_cfg
        self.gmm_cfg = gmm_cfg
        self.low_conf_threshold = low_conf_threshold

    @staticmethod
    def _speaker_map(cluster_ids: list[int]) -> dict[int, str]:
        unique = sorted(set(cluster_ids))
        return {cluster_id: f"Speaker_{idx + 1}" for idx, cluster_id in enumerate(unique)}

    def _build_plots(
        self,
        reduced: np.ndarray,
        hdb_labels: np.ndarray,
        gmm_labels: np.ndarray,
        gmm_probs: np.ndarray,
        output_dir: Path,
        gt_labels: np.ndarray | None = None,
    ) -> None:
        output_dir.mkdir(parents=True, exist_ok=True)

        fig, ax = plt.subplots(figsize=(8, 6))
        scatter = ax.scatter(reduced[:, 0], reduced[:, 1], c=hdb_labels, cmap="tab20", s=25)
        ax.set_title("UMAP + HDBSCAN Clustering")
        ax.set_xlabel("UMAP-1")
        ax.set_ylabel("UMAP-2")
        fig.colorbar(scatter, ax=ax, label="HDBSCAN Label")
        fig.tight_layout()
        fig.savefig(output_dir / "umap_hdbscan.png", dpi=180)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(8, 6))
        confidence = np.max(gmm_probs, axis=1)
        scatter = ax.scatter(
            reduced[:, 0],
            reduced[:, 1],
            c=gmm_labels,
            cmap="tab20",
            s=25,
            alpha=np.clip(confidence, 0.2, 1.0),
        )
        ax.set_title("UMAP + HDBSCAN-informed GMM")
        ax.set_xlabel("UMAP-1")
        ax.set_ylabel("UMAP-2")
        fig.colorbar(scatter, ax=ax, label="GMM Cluster")
        fig.tight_layout()
        fig.savefig(output_dir / "umap_hdbscan_gmm.png", dpi=180)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(8, 4))
        ax.hist(confidence, bins=20, color="steelblue", alpha=0.85)
        ax.set_title("GMM Assignment Confidence")
        ax.set_xlabel("P(max cluster)")
        ax.set_ylabel("Count")
        fig.tight_layout()
        fig.savefig(output_dir / "gmm_confidence_hist.png", dpi=180)
        plt.close(fig)

        if gt_labels is not None and len(gt_labels) == len(gmm_labels):
            contingency_df = pd.crosstab(
                pd.Series(gt_labels, name="ground_truth"),
                pd.Series(gmm_labels, name="predicted"),
            )
            fig, ax = plt.subplots(figsize=(8, 6))
            im = ax.imshow(contingency_df.values, aspect="auto", cmap="Blues")
            ax.set_title("Contingency Matrix")
            ax.set_xlabel("Predicted")
            ax.set_ylabel("Ground Truth")
            ax.set_xticks(np.arange(contingency_df.shape[1]))
            ax.set_xticklabels(contingency_df.columns.astype(str))
            ax.set_yticks(np.arange(contingency_df.shape[0]))
            ax.set_yticklabels(contingency_df.index.astype(str))
            fig.colorbar(im, ax=ax)
            fig.tight_layout()
            fig.savefig(output_dir / "contingency_matrix.png", dpi=180)
            plt.close(fig)

    def fit(self, embeddings: np.ndarray, gt_labels: np.ndarray | None = None) -> dict[str, Any]:
        reducer = umap.UMAP(**self.umap_cfg)
        reduced = reducer.fit_transform(embeddings)

        hdb = hdbscan.HDBSCAN(**self.hdbscan_cfg)
        hdb_labels = hdb.fit_predict(reduced)

        unique_hdb = sorted(label for label in np.unique(hdb_labels) if label != -1)
        n_components = len(unique_hdb)
        if n_components < 2:
            raise ValueError(
                f"HDBSCAN found {n_components} non-noise cluster(s). "
                "At least 2 clusters are required for speaker diarization."
            )

        gmm = GaussianMixture(n_components=n_components, **self.gmm_cfg)
        hdb_core_mask = hdb_labels != -1
        gmm_train = reduced[hdb_core_mask]
        if len(gmm_train) < n_components:
            raise ValueError("There are fewer non-noise HDBSCAN points than GMM components.")

        centroids = []
        weights = []
        for label in unique_hdb:
            label_mask = hdb_labels == label
            centroids.append(reduced[label_mask].mean(axis=0))
            weights.append(float(np.sum(label_mask)))
        gmm.means_init = np.vstack(centroids)
        gmm.weights_init = np.array(weights, dtype=np.float64) / np.sum(weights)
        gmm.fit(gmm_train)

        gmm_probs = gmm.predict_proba(reduced)
        gmm_labels = np.argmax(gmm_probs, axis=1)
        top_probs = np.max(gmm_probs, axis=1)

        speaker_mapping = self._speaker_map(gmm_labels.tolist())
        metrics = {
            "cluster_count_gmm": float(n_components),
            "cluster_count_hdbscan": float(len(unique_hdb)),
            "hdbscan_noise_ratio": float(np.mean(hdb_labels == -1)),
            "gmm_confidence_mean": float(np.mean(top_probs)),
            "gmm_confidence_median": float(np.median(top_probs)),
            "gmm_low_conf_share": float(np.mean(top_probs < self.low_conf_threshold)),
        }

        if gt_labels is not None and len(gt_labels) == len(gmm_labels):
            metrics.update(
                {
                    "ari": float(adjusted_rand_score(gt_labels, gmm_labels)),
                    "nmi": float(normalized_mutual_info_score(gt_labels, gmm_labels)),
                    "homogeneity": float(homogeneity_score(gt_labels, gmm_labels)),
                    "completeness": float(completeness_score(gt_labels, gmm_labels)),
                    "v_measure": float(v_measure_score(gt_labels, gmm_labels)),
                }
            )

        return {
            "umap_model": reducer,
            "hdbscan_model": hdb,
            "gmm_model": gmm,
            "embedding_dim": int(embeddings.shape[1]),
            "reduced_embeddings": reduced,
            "hdbscan_labels": hdb_labels,
            "gmm_labels": gmm_labels,
            "gmm_probabilities": gmm_probs,
            "speaker_mapping": speaker_mapping,
            "metrics": metrics,
            "n_components": n_components,
            "gt_labels": gt_labels,
        }

    @staticmethod
    def save_artifacts(model_bundle: dict[str, Any], destination: Path) -> dict[str, Path]:
        destination.mkdir(parents=True, exist_ok=True)

        file_paths = {
            "umap_model": destination / "umap_model.pkl",
            "hdbscan_model": destination / "hdbscan_model.pkl",
            "gmm_model": destination / "gmm_model.pkl",
            "speaker_mapping": destination / "speaker_mapping.json",
            "metadata": destination / "metadata.json",
        }

        with file_paths["umap_model"].open("wb") as f:
            pickle.dump(model_bundle["umap_model"], f)
        with file_paths["hdbscan_model"].open("wb") as f:
            pickle.dump(model_bundle["hdbscan_model"], f)
        with file_paths["gmm_model"].open("wb") as f:
            pickle.dump(model_bundle["gmm_model"], f)
        file_paths["speaker_mapping"].write_text(
            json.dumps(model_bundle["speaker_mapping"], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        metadata = {
            "n_components": model_bundle["n_components"],
            "embedding_dim": int(model_bundle["embedding_dim"]),
            "speechbrain_model_id": model_bundle.get("speechbrain_model_id"),
            "meeting_id": model_bundle.get("meeting_id"),
            "audio_stem": model_bundle.get("audio_stem"),
            "audio_fingerprint": model_bundle.get("audio_fingerprint"),
        }
        file_paths["metadata"].write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return file_paths


class SpeakerClusteringInferencer:
    REQUIRED_ARTIFACT_FILES = (
        "umap_model.pkl",
        "hdbscan_model.pkl",
        "gmm_model.pkl",
        "speaker_mapping.json",
        "metadata.json",
    )

    def __init__(
        self,
        umap_model: Any,
        hdbscan_model: Any,
        gmm_model: Any,
        speaker_mapping: dict[int, str],
        low_conf_threshold: float,
    ):
        self.umap_model = umap_model
        self.hdbscan_model = hdbscan_model
        self.gmm_model = gmm_model
        self.speaker_mapping = speaker_mapping
        self.low_conf_threshold = low_conf_threshold

    @classmethod
    def from_artifacts(
        cls,
        artifact_dir: Path,
        low_conf_threshold: float,
        expected_embedding_dim: int | None = None,
        expected_model_id: str | None = None,
        expected_provenance: dict[str, Any] | None = None,
    ):
        cls._validate_artifact_dir(
            artifact_dir=artifact_dir,
            expected_embedding_dim=expected_embedding_dim,
            expected_model_id=expected_model_id,
            expected_provenance=expected_provenance,
        )
        with (artifact_dir / "umap_model.pkl").open("rb") as f:
            umap_model = pickle.load(f)
        with (artifact_dir / "hdbscan_model.pkl").open("rb") as f:
            hdbscan_model = pickle.load(f)
        with (artifact_dir / "gmm_model.pkl").open("rb") as f:
            gmm_model = pickle.load(f)
        speaker_mapping_json = json.loads(
            (artifact_dir / "speaker_mapping.json").read_text(encoding="utf-8")
        )
        speaker_mapping = {int(k): v for k, v in speaker_mapping_json.items()}
        return cls(umap_model, hdbscan_model, gmm_model, speaker_mapping, low_conf_threshold)

    @classmethod
    def _validate_artifact_dir(
        cls,
        artifact_dir: Path,
        expected_embedding_dim: int | None,
        expected_model_id: str | None,
        expected_provenance: dict[str, Any] | None = None,
    ) -> None:
        missing = [
            file_name
            for file_name in cls.REQUIRED_ARTIFACT_FILES
            if not (artifact_dir / file_name).exists()
        ]
        if missing:
            raise FileNotFoundError(
                f"Diarization artifact directory is incomplete: missing {missing}"
            )

        metadata = json.loads((artifact_dir / "metadata.json").read_text(encoding="utf-8"))
        artifact_dim = metadata.get("embedding_dim")
        if expected_embedding_dim is not None and artifact_dim != expected_embedding_dim:
            raise ValueError(
                "Diarization artifact embedding dimension mismatch: "
                f"expected {expected_embedding_dim}, got {artifact_dim}."
            )

        artifact_model_id = metadata.get("speechbrain_model_id")
        if (
            expected_model_id is not None
            and artifact_model_id is not None
            and artifact_model_id != expected_model_id
        ):
            raise ValueError(
                "Diarization artifact model mismatch: "
                f"expected {expected_model_id}, got {artifact_model_id}."
            )

        if expected_provenance is not None:
            check_artifact_provenance(
                artifact_metadata=metadata,
                expected=expected_provenance,
            )

    def predict(self, embeddings: np.ndarray) -> dict[str, np.ndarray]:
        reduced = self.umap_model.transform(embeddings)
        hdb_labels, _ = hdbscan.approximate_predict(self.hdbscan_model, reduced)
        gmm_probs = self.gmm_model.predict_proba(reduced)
        gmm_labels = np.argmax(gmm_probs, axis=1)
        return {
            "reduced": reduced,
            "hdbscan_labels": hdb_labels,
            "gmm_probabilities": gmm_probs,
            "gmm_labels": gmm_labels,
        }


class MLflowRunResolver:
    def __init__(self, cfg: dict[str, Any]):
        self.cfg = cfg
        setup_mlflow_experiment(
            cfg["experiment_name"],
            tracking_uri=cfg["tracking_uri"],
        )

    def resolve_run_id(self, explicit_run_id: str | None = None) -> str:
        return require_explicit_infer_run_id(
            explicit_run_id or self.cfg.get("explicit_run_id")
        )


class Diarizer:
    def __init__(
        self,
        diar_cfg: dict[str, Any] | None = None,
        clust_cfg: dict[str, Any] | None = None,
        mlflow_cfg: dict[str, Any] | None = None,
    ):
        self.diar_cfg = diar_cfg or DIARIZATION_CONFIG
        self.clust_cfg = clust_cfg or CLUSTERING_CONFIG
        self.mlflow_cfg = mlflow_cfg or MLFLOW_CONFIG

        self.extractor = EmbeddingExtractor(
            model_id=self.diar_cfg["speechbrain_model_id"],
            sample_rate=self.diar_cfg["sample_rate"],
        )
        self.resolver = MLflowRunResolver(self.mlflow_cfg)

    @staticmethod
    def _time_to_slice(start_s: float, end_s: float, sr: int, n_samples: int) -> tuple[int, int]:
        start_idx = int(max(0, round(start_s * sr)))
        end_idx = int(min(n_samples, round(end_s * sr)))
        return start_idx, max(start_idx + 1, end_idx)

    def _load_audio(self, audio_path: str | Path) -> np.ndarray:
        samples, _ = librosa.load(
            str(audio_path), sr=self.diar_cfg["sample_rate"], mono=True
        )
        return samples.astype(np.float32)

    def _build_vad_training_audio(self, samples: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
        sr = self.diar_cfg["sample_rate"]
        top_db = float(self.diar_cfg["vad_top_db"])
        trimmed, trim_idx = librosa.effects.trim(samples, top_db=top_db)

        skip_start_samples = int(round(float(self.diar_cfg["skip_start_sec"]) * sr))
        skip_end_samples = int(round(float(self.diar_cfg["skip_end_sec"]) * sr))
        start_idx = min(skip_start_samples, len(trimmed))
        end_idx = max(start_idx, len(trimmed) - skip_end_samples)
        train_samples = trimmed[start_idx:end_idx]

        metadata = {
            "vad_top_db": top_db,
            "trim_start_sample": int(trim_idx[0]),
            "trim_end_sample": int(trim_idx[1]),
            "skip_start_sec": float(self.diar_cfg["skip_start_sec"]),
            "skip_end_sec": float(self.diar_cfg["skip_end_sec"]),
            "train_audio_duration_s": round(len(train_samples) / sr, 3),
        }
        return train_samples.astype(np.float32), metadata

    def _build_vad_training_windows(self, n_samples: int) -> list[EmbeddingWindow]:
        sr = self.diar_cfg["sample_rate"]
        duration_s = n_samples / sr
        window_s = float(self.diar_cfg["train_window_s"])
        step_s = float(self.diar_cfg["train_step_s"])
        if duration_s < window_s:
            return []

        starts = np.arange(0.0, duration_s - window_s + 1e-9, step_s)
        return [
            EmbeddingWindow(
                start=round(float(start), 3),
                end=round(float(start + window_s), 3),
                source_segment_ids=[],
            )
            for start in starts
        ]

    @staticmethod
    def _build_asr_segment_windows(segments: list[dict]) -> list[EmbeddingWindow]:
        return [
            EmbeddingWindow(
                start=float(seg["start"]),
                end=float(seg["end"]),
                source_segment_ids=[int(seg["id"])],
            )
            for seg in segments
        ]

    @staticmethod
    def _validate_input_segments(segments: list[dict]) -> None:
        required_fields = ("start", "end", "text")
        for idx, seg in enumerate(segments):
            missing = [field for field in required_fields if field not in seg]
            if missing:
                raise ValueError(f"Segment {idx} is missing required fields: {missing}")

            try:
                start = float(seg["start"])
                end = float(seg["end"])
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Segment {idx} has invalid start/end values.") from exc

            if end < start:
                raise ValueError(f"Segment {idx} has negative duration.")

    @staticmethod
    def _ensure_segment_ids(segments: list[dict]) -> list[dict]:
        normalized = []
        for idx, seg in enumerate(segments):
            normalized.append({**seg, "id": int(seg.get("id", idx))})
        return normalized

    @staticmethod
    def _is_diarizable_segment(seg: dict) -> bool:
        duration = float(seg["end"]) - float(seg["start"])
        return duration > 0 and bool(str(seg.get("text", "")).strip())

    @classmethod
    def _split_diarizable_segments(cls, segments: list[dict]) -> tuple[list[dict], list[int]]:
        diarizable: list[dict] = []
        skipped_ids: list[int] = []
        for seg in segments:
            if cls._is_diarizable_segment(seg):
                diarizable.append(seg)
            else:
                skipped_ids.append(int(seg["id"]))
        return diarizable, skipped_ids

    @staticmethod
    def _empty_diarization_fields(seg: dict) -> dict:
        return {
            **seg,
            "speaker": None,
            "prob": None,
            "speaker_second": None,
            "prob_second": None,
            "was_hdbscan_noise": False,
        }

    @classmethod
    def _restore_skipped_segments(
        cls,
        original_segments: list[dict],
        diarized_segments: list[dict],
    ) -> list[dict]:
        diarized_by_id = {int(seg["id"]): seg for seg in diarized_segments}
        diarized_order = sorted(
            diarized_segments,
            key=lambda item: (float(item["start"]), float(item["end"])),
        )

        restored: list[dict] = []
        for seg in original_segments:
            seg_id = int(seg["id"])
            if seg_id in diarized_by_id:
                restored.append(diarized_by_id[seg_id])
                continue

            if not diarized_order:
                restored.append(cls._empty_diarization_fields(seg))
                continue

            midpoint = (float(seg["start"]) + float(seg["end"])) / 2
            nearest = min(
                diarized_order,
                key=lambda item: abs(
                    midpoint - ((float(item["start"]) + float(item["end"])) / 2)
                ),
            )
            restored.append(
                {
                    **seg,
                    "speaker": nearest.get("speaker"),
                    "prob": nearest.get("prob"),
                    "speaker_second": nearest.get("speaker_second"),
                    "prob_second": nearest.get("prob_second"),
                    "was_hdbscan_noise": nearest.get("was_hdbscan_noise", False),
                }
            )

        return restored

    @staticmethod
    def _validate_output_segments(segments: list[dict]) -> None:
        required_fields = (
            "speaker",
            "prob",
            "speaker_second",
            "prob_second",
            "was_hdbscan_noise",
        )
        for idx, seg in enumerate(segments):
            missing = [field for field in required_fields if field not in seg]
            if missing:
                raise ValueError(
                    f"Diarized output segment {idx} is missing required fields: {missing}"
                )

            prob = seg["prob"]
            if prob is not None and not 0.0 <= float(prob) <= 1.0:
                raise ValueError(f"Diarized output segment {idx} has invalid prob={prob}.")

            prob_second = seg["prob_second"]
            if prob_second is not None and not 0.0 <= float(prob_second) <= 1.0:
                raise ValueError(
                    f"Diarized output segment {idx} has invalid prob_second={prob_second}."
                )

    def _extract_embeddings(
        self,
        audio_samples: np.ndarray,
        windows: list[EmbeddingWindow],
    ) -> np.ndarray:
        sr = self.diar_cfg["sample_rate"]
        embeddings = []
        for window in windows:
            start_idx, end_idx = self._time_to_slice(
                window.start, window.end, sr, len(audio_samples)
            )
            chunk = audio_samples[start_idx:end_idx]
            embeddings.append(self.extractor.extract(chunk))
        return np.vstack(embeddings)

    @staticmethod
    def _extract_gt_labels(segments: list[dict], windows: list[EmbeddingWindow]) -> np.ndarray | None:
        seg_lookup = {int(seg["id"]): seg for seg in segments}
        candidates: list[str] = []
        for window in windows:
            labels = []
            for seg_id in window.source_segment_ids:
                seg = seg_lookup[seg_id]
                label = (
                    seg.get("ground_truth")
                    or seg.get("speaker_gt")
                    or seg.get("label")
                    or seg.get("speaker")
                )
                if label is not None:
                    labels.append(str(label))
            if not labels:
                return None
            candidates.append(max(set(labels), key=labels.count))
        return np.array(candidates)

    def _aggregate_predictions_to_segments(
        self,
        segments: list[dict],
        windows: list[EmbeddingWindow],
        gmm_probs: np.ndarray,
        hdb_labels: np.ndarray,
        speaker_mapping: dict[int, str],
    ) -> list[dict]:
        per_segment_probs: dict[int, list[np.ndarray]] = {int(seg["id"]): [] for seg in segments}
        per_segment_noise: dict[int, bool] = {int(seg["id"]): False for seg in segments}

        for idx, window in enumerate(windows):
            for seg_id in window.source_segment_ids:
                per_segment_probs[seg_id].append(gmm_probs[idx])
                per_segment_noise[seg_id] = per_segment_noise[seg_id] or (hdb_labels[idx] == -1)

        enriched_segments = []
        threshold = self.diar_cfg["second_speaker_threshold"]
        for seg in segments:
            seg_id = int(seg["id"])
            probs_stack = per_segment_probs.get(seg_id, [])
            if not probs_stack:
                merged = {**seg, "speaker": None, "prob": None, "speaker_second": None, "prob_second": None}
                merged["was_hdbscan_noise"] = False
                enriched_segments.append(merged)
                continue

            avg_prob = np.mean(np.vstack(probs_stack), axis=0)
            sorted_idx = np.argsort(avg_prob)[::-1]
            top_cluster = int(sorted_idx[0])
            top_prob = float(avg_prob[top_cluster])
            second_cluster = int(sorted_idx[1]) if len(sorted_idx) > 1 else top_cluster
            second_prob = float(avg_prob[second_cluster]) if len(sorted_idx) > 1 else top_prob

            top_speaker = speaker_mapping.get(top_cluster, f"Speaker_{top_cluster + 1}")
            second_speaker = (
                speaker_mapping.get(second_cluster, f"Speaker_{second_cluster + 1}")
                if top_prob < threshold and len(sorted_idx) > 1
                else None
            )

            merged = {
                **seg,
                "speaker": top_speaker,
                "prob": round(top_prob, 4),
                "speaker_second": second_speaker,
                "prob_second": round(second_prob, 4) if second_speaker is not None else None,
                "was_hdbscan_noise": bool(per_segment_noise[seg_id]),
            }
            enriched_segments.append(merged)

        return enriched_segments

    def _quality_gate_kwargs(
        self, previous_speaker_count: int | None = None
    ) -> dict[str, Any]:
        return {
            "previous_speaker_count": previous_speaker_count,
            "min_speakers": int(self.diar_cfg.get("min_speakers", 2)),
            "max_speakers": int(self.diar_cfg.get("max_speakers", 0) or 0),
            "collapse_ratio": float(
                self.diar_cfg.get("speaker_count_collapse_ratio", 0.5)
            ),
            "max_dominant_share": float(
                self.diar_cfg.get("max_dominant_speaker_share", 0.90)
            ),
        }

    def _validate_cluster_quality(
        self,
        model_bundle: dict[str, Any],
        previous_speaker_count: int | None = None,
        run_id: str | None = None,
    ) -> None:
        cluster_count = int(model_bundle["metrics"].get("cluster_count_gmm", 0))
        gmm_labels = model_bundle.get("gmm_labels")
        shares = (
            speaker_label_shares(list(gmm_labels)) if gmm_labels is not None else None
        )
        raise_if_quality_gates_fail(
            speaker_count=cluster_count,
            speaker_shares=shares,
            run_id=run_id,
            **self._quality_gate_kwargs(previous_speaker_count),
        )

    def _validate_annotation_quality(
        self,
        segments: list[dict],
        previous_speaker_count: int | None = None,
        run_id: str | None = None,
    ) -> int:
        speakers = [seg.get("speaker") for seg in segments if seg.get("speaker")]
        speaker_count = len(set(speakers))
        raise_if_quality_gates_fail(
            speaker_count=speaker_count,
            speaker_shares=speaker_label_shares(speakers),
            run_id=run_id,
            **self._quality_gate_kwargs(previous_speaker_count),
        )
        return speaker_count

    def _download_run_artifacts(self, run_id: str) -> Path:
        artifacts_cfg = self.mlflow_cfg.get("artifact_subdirs", {})
        models_subdir = artifacts_cfg.get("models", "models")
        local_path = mlflow.artifacts.download_artifacts(run_id=run_id, artifact_path=models_subdir)
        return Path(local_path)

    def _log_training(
        self,
        model_bundle: dict[str, Any],
        run_name: str,
        windows: list[EmbeddingWindow],
        training_metadata: dict[str, Any],
    ) -> str:
        setup_mlflow_experiment(
            self.mlflow_cfg["experiment_name"],
            tracking_uri=self.mlflow_cfg["tracking_uri"],
        )

        run_prefix = self.mlflow_cfg.get("run_name_prefix", "speaker_diarization")
        final_run_name = f"{run_prefix}_{run_name}"

        artifacts_cfg = self.mlflow_cfg.get("artifact_subdirs", {})
        models_subdir = artifacts_cfg.get("models", "models")
        plots_subdir = artifacts_cfg.get("plots", "plots")
        analysis_subdir = artifacts_cfg.get("analysis", "analysis")
        metadata_subdir = artifacts_cfg.get("metadata", "metadata")

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            models_dir = tmp_dir / models_subdir
            plots_dir = tmp_dir / plots_subdir
            analysis_dir = tmp_dir / analysis_subdir
            metadata_dir = tmp_dir / metadata_subdir
            analysis_dir.mkdir(parents=True, exist_ok=True)
            metadata_dir.mkdir(parents=True, exist_ok=True)

            SpeakerClusteringTrainer.save_artifacts(model_bundle, models_dir)
            trainer = SpeakerClusteringTrainer(
                self.clust_cfg["umap"],
                self.clust_cfg["hdbscan"],
                self.clust_cfg["gmm"],
                low_conf_threshold=self.diar_cfg["second_speaker_threshold"],
            )
            trainer._build_plots(
                reduced=model_bundle["reduced_embeddings"],
                hdb_labels=model_bundle["hdbscan_labels"],
                gmm_labels=model_bundle["gmm_labels"],
                gmm_probs=model_bundle["gmm_probabilities"],
                output_dir=plots_dir,
                gt_labels=model_bundle.get("gt_labels"),
            )

            assignments = pd.DataFrame(
                {
                    "window_idx": np.arange(len(windows)),
                    "start": [w.start for w in windows],
                    "end": [w.end for w in windows],
                    "source_segment_ids": [",".join(map(str, w.source_segment_ids)) for w in windows],
                    "hdbscan_label": model_bundle["hdbscan_labels"],
                    "gmm_label": model_bundle["gmm_labels"],
                    "gmm_prob": np.max(model_bundle["gmm_probabilities"], axis=1),
                }
            )
            assignments.to_csv(
                analysis_dir / "window_assignments.csv",
                index=False,
                encoding="utf-8",
            )

            run_summary = {
                "metrics": model_bundle["metrics"],
                "speaker_mapping": model_bundle["speaker_mapping"],
                "diarization_config": self.diar_cfg,
                "clustering_config": self.clust_cfg,
                "training_metadata": training_metadata,
            }
            (metadata_dir / "run_summary.json").write_text(
                json.dumps(run_summary, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )

            with mlflow.start_run(run_name=final_run_name) as run:
                mlflow.log_params(
                    {
                        "speechbrain_model_id": self.diar_cfg["speechbrain_model_id"],
                        "embedding_dim": self.diar_cfg["embedding_dim"],
                        "vad_top_db": self.diar_cfg["vad_top_db"],
                        "skip_start_sec": self.diar_cfg["skip_start_sec"],
                        "skip_end_sec": self.diar_cfg["skip_end_sec"],
                        "train_window_s": self.diar_cfg["train_window_s"],
                        "train_step_s": self.diar_cfg["train_step_s"],
                        "umap_n_neighbors": self.clust_cfg["umap"]["n_neighbors"],
                        "umap_n_components": self.clust_cfg["umap"]["n_components"],
                        "umap_min_dist": self.clust_cfg["umap"]["min_dist"],
                        "hdbscan_min_cluster_size": self.clust_cfg["hdbscan"]["min_cluster_size"],
                        "hdbscan_min_samples": self.clust_cfg["hdbscan"]["min_samples"],
                        "gmm_reg_covar": self.clust_cfg["gmm"]["reg_covar"],
                        "gmm_n_init": self.clust_cfg["gmm"].get("n_init"),
                        "second_speaker_threshold": self.diar_cfg["second_speaker_threshold"],
                    }
                )
                mlflow.log_metrics(model_bundle["metrics"])
                mlflow.log_artifacts(str(models_dir), artifact_path=models_subdir)
                mlflow.log_artifacts(str(plots_dir), artifact_path=plots_subdir)
                mlflow.log_artifacts(str(analysis_dir), artifact_path=analysis_subdir)
                mlflow.log_artifacts(str(metadata_dir), artifact_path=metadata_subdir)
                return run.info.run_id

    def annotate(
        self,
        audio_path: str | Path,
        segments: list[dict],
        mode: str | None = None,
        run_id: str | None = None,
        meeting_id: str | None = None,
        previous_speaker_count: int | None = None,
    ) -> dict[str, Any]:
        mode = mode or self.diar_cfg["mode"]
        if mode not in {"train", "infer"}:
            raise ValueError("Diarization mode must be 'train' or 'infer'.")
        self._validate_input_segments(segments)
        segments = self._ensure_segment_ids(segments)
        diarizable_segments, skipped_segment_ids = self._split_diarizable_segments(segments)
        if len(diarizable_segments) < self.diar_cfg["min_required_segments"]:
            raise ValueError("Not enough segments for diarization.")

        audio_path = Path(audio_path)
        fingerprint = compute_audio_fingerprint(audio_path)
        provenance = build_artifact_provenance(
            audio_fingerprint=fingerprint,
            speechbrain_model_id=self.diar_cfg["speechbrain_model_id"],
            embedding_dim=int(self.diar_cfg["embedding_dim"]),
            meeting_id=meeting_id,
        )

        samples = self._load_audio(audio_path)
        segment_windows = self._build_asr_segment_windows(diarizable_segments)
        if len(segment_windows) < self.diar_cfg["min_required_embedding_units"]:
            raise ValueError("Not enough ASR segments for diarization inference.")

        segment_embeddings = self._extract_embeddings(samples, segment_windows)

        if mode == "train":
            train_samples, training_metadata = self._build_vad_training_audio(samples)
            training_metadata = {**training_metadata, "provenance": provenance}
            train_windows = self._build_vad_training_windows(len(train_samples))
            if len(train_windows) < self.diar_cfg["min_required_embedding_units"]:
                raise ValueError("Not enough VAD-grid windows for diarization training.")

            train_embeddings = self._extract_embeddings(train_samples, train_windows)
            trainer = SpeakerClusteringTrainer(
                self.clust_cfg["umap"],
                self.clust_cfg["hdbscan"],
                self.clust_cfg["gmm"],
                low_conf_threshold=self.diar_cfg["second_speaker_threshold"],
            )
            model_bundle = trainer.fit(train_embeddings, gt_labels=None)
            model_bundle["speechbrain_model_id"] = self.diar_cfg["speechbrain_model_id"]
            model_bundle["meeting_id"] = meeting_id
            model_bundle["audio_stem"] = audio_path.stem
            model_bundle["audio_fingerprint"] = fingerprint
            self._validate_cluster_quality(
                model_bundle,
                previous_speaker_count=previous_speaker_count,
            )
            resolved_run_id = self._log_training(
                model_bundle=model_bundle,
                run_name=audio_path.stem,
                windows=train_windows,
                training_metadata=training_metadata,
            )
            inferencer = SpeakerClusteringInferencer(
                umap_model=model_bundle["umap_model"],
                hdbscan_model=model_bundle["hdbscan_model"],
                gmm_model=model_bundle["gmm_model"],
                speaker_mapping=model_bundle["speaker_mapping"],
                low_conf_threshold=self.diar_cfg["second_speaker_threshold"],
            )
            pred = inferencer.predict(segment_embeddings)
            prediction = {
                "hdbscan_labels": pred["hdbscan_labels"],
                "gmm_probabilities": pred["gmm_probabilities"],
                "speaker_mapping": inferencer.speaker_mapping,
            }
            metrics = model_bundle["metrics"]
            train_windows_count = len(train_windows)
            train_metadata = training_metadata
        else:
            resolved_run_id = self.resolver.resolve_run_id(
                explicit_run_id=run_id or self.mlflow_cfg.get("explicit_run_id")
            )
            try:
                mlflow_run = mlflow.get_run(resolved_run_id)
                check_run_name_matches_audio(
                    getattr(mlflow_run.info, "run_name", None),
                    audio_path.stem,
                )
            except DiarizationPolicyError:
                raise
            except Exception:
                pass
            artifacts_dir = self._download_run_artifacts(resolved_run_id)
            inferencer = SpeakerClusteringInferencer.from_artifacts(
                artifacts_dir,
                low_conf_threshold=self.diar_cfg["second_speaker_threshold"],
                expected_embedding_dim=self.diar_cfg["embedding_dim"],
                expected_model_id=self.diar_cfg["speechbrain_model_id"],
                expected_provenance=provenance,
            )
            pred = inferencer.predict(segment_embeddings)
            prediction = {
                "hdbscan_labels": pred["hdbscan_labels"],
                "gmm_probabilities": pred["gmm_probabilities"],
                "speaker_mapping": inferencer.speaker_mapping,
            }
            metrics = {}
            train_windows_count = None
            train_metadata = {"provenance": provenance}

        diarized_segments = self._aggregate_predictions_to_segments(
            segments=diarizable_segments,
            windows=segment_windows,
            gmm_probs=prediction["gmm_probabilities"],
            hdb_labels=prediction["hdbscan_labels"],
            speaker_mapping=prediction["speaker_mapping"],
        )
        enriched_segments = self._restore_skipped_segments(segments, diarized_segments)
        speaker_count = self._validate_annotation_quality(
            enriched_segments,
            previous_speaker_count=previous_speaker_count,
            run_id=resolved_run_id,
        )
        self._validate_output_segments(enriched_segments)

        diagnostics = {
            "mode": mode,
            "status": "ok",
            "run_id": resolved_run_id,
            "windows_count": len(segment_windows),
            "train_windows_count": train_windows_count,
            "segments_count": len(segments),
            "speaker_count": speaker_count,
            "skipped_segments_count": len(skipped_segment_ids),
            "skipped_segment_ids": skipped_segment_ids[:50],
            "training_metadata": train_metadata,
            "provenance": provenance,
            "metrics": metrics,
        }
        return {"segments": enriched_segments, "diagnostics": diagnostics}

