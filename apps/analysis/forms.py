"""Forms for analysis web actions (NER prediction import)."""

from __future__ import annotations

import json
from typing import Any

from django import forms
from django.utils.translation import gettext as _
from django.utils.translation import gettext_lazy as _lazy


class NerPredictionRunForm(forms.Form):
    """Multipart form for importing NER prediction JSONL for a meeting."""

    prediction_file = forms.FileField(
        label=_lazy("NER prediction JSONL"),
        widget=forms.ClearableFileInput(
            attrs={
                "class": "mep-input",
                "accept": ".jsonl,application/x-ndjson,text/plain",
            }
        ),
    )
    pipeline_version = forms.CharField(
        label=_lazy("Pipeline version"),
        max_length=100,
        initial="web-v1",
        widget=forms.TextInput(attrs={"class": "mep-input"}),
    )
    review_threshold = forms.FloatField(
        label=_lazy("Review threshold"),
        initial=0.7,
        min_value=0.0,
        max_value=1.0,
        widget=forms.NumberInput(
            attrs={
                "class": "mep-input",
                "step": "0.01",
                "min": "0",
                "max": "1",
            }
        ),
    )
    allow_unknown_categories = forms.BooleanField(
        required=False,
        label=_lazy("Allow unknown categories"),
        initial=False,
        widget=forms.CheckboxInput(attrs={"class": "mep-check"}),
    )

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._predictions: list[dict[str, Any]] = []

    @property
    def predictions(self) -> list[dict[str, Any]]:
        return self._predictions

    def clean_pipeline_version(self) -> str:
        version = (self.cleaned_data.get("pipeline_version") or "").strip()
        if not version:
            raise forms.ValidationError(_("Pipeline version is required."))
        return version

    def clean_prediction_file(self):
        uploaded = self.cleaned_data["prediction_file"]
        try:
            raw = uploaded.read()
            if isinstance(raw, bytes):
                text = raw.decode("utf-8")
            else:
                text = str(raw)
        except UnicodeDecodeError as exc:
            raise forms.ValidationError(
                _("Prediction file must be UTF-8 encoded JSONL.")
            ) from exc
        finally:
            try:
                uploaded.seek(0)
            except Exception:
                pass

        if not text.strip():
            raise forms.ValidationError(_("Prediction file is empty."))

        predictions: list[dict[str, Any]] = []
        for line_no, line in enumerate(text.splitlines(), start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                row = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise forms.ValidationError(
                    _("Failed to parse JSONL on line {line_no}: {error}").format(
                        line_no=line_no, error=exc
                    )
                ) from exc
            if not isinstance(row, dict):
                raise forms.ValidationError(
                    _("JSONL row on line {line_no} must be an object.").format(
                        line_no=line_no
                    )
                )
            predictions.append(row)

        if not predictions:
            raise forms.ValidationError(_("No prediction rows found in JSONL."))

        self._predictions = predictions
        return uploaded
