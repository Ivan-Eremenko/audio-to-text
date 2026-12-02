"""Forms for core web entry points (upload / transcript import)."""

from __future__ import annotations

from pathlib import Path

from django import forms
from django.utils.translation import gettext as _
from django.utils.translation import gettext_lazy as _lazy

from apps.meetings.audio_upload import (
    ALLOWED_AUDIO_EXTENSIONS,
    EXTRACTABLE_MEDIA_EXTENSIONS,
    allowed_extensions_label,
)
from apps.meetings.telemost_import import TelemostParseError, parse_telemost_txt
from apps.projects.models import Project
from apps.projects.permissions import (
    can_import_meeting_to_project,
    get_importable_projects,
)
from src.contracts.transcript import MeetingTranscript


class CreateProjectForm(forms.Form):
    """Minimal form to create a project and become its project manager."""

    name = forms.CharField(
        label=_lazy("New project name"),
        max_length=500,
        widget=forms.TextInput(
            attrs={
                "class": "mep-input",
                "placeholder": _lazy("e.g. SocPharma"),
            }
        ),
    )
    description = forms.CharField(
        required=False,
        label=_lazy("Description"),
        max_length=2000,
        widget=forms.TextInput(
            attrs={
                "class": "mep-input",
                "placeholder": _lazy("Optional"),
            }
        ),
    )

    def clean_name(self) -> str:
        name = (self.cleaned_data.get("name") or "").strip()
        if not name:
            raise forms.ValidationError(_("Project name is required."))
        return name


class _ImportableProjectFormMixin:
    """Shared project queryset / permission checks for upload forms."""

    user = None

    def _configure_project_queryset(self) -> None:
        if self.user is not None:
            self.fields["project"].queryset = get_importable_projects(self.user)
        else:
            self.fields["project"].queryset = Project.objects.none()

    def clean_project(self) -> Project:
        project = self.cleaned_data["project"]
        if self.user is None or not can_import_meeting_to_project(self.user, project):
            raise forms.ValidationError(
                _("You do not have permission to import meetings into this project.")
            )
        return project

    def _require_importable_projects(self):
        if not self.fields["project"].queryset.exists():
            raise forms.ValidationError(
                _("No importable projects. Ask for project_manager or analyst access.")
            )


class AudioUploadForm(_ImportableProjectFormMixin, forms.Form):
    """Multipart form for uploading audio into a Meeting stub (pre-ASR)."""

    project = forms.ModelChoiceField(
        queryset=Project.objects.none(),
        empty_label=_lazy("Select a project"),
        widget=forms.Select(attrs={"class": "mep-input"}),
    )
    audio = forms.FileField(
        label=_lazy("Audio or video file"),
        widget=forms.ClearableFileInput(
            attrs={
                "class": "mep-input",
                "accept": "audio/*,video/*," + ",".join(sorted(ALLOWED_AUDIO_EXTENSIONS)),
            }
        ),
    )
    title = forms.CharField(
        label=_lazy("Meeting title"),
        max_length=500,
        widget=forms.TextInput(
            attrs={
                "class": "mep-input",
                "placeholder": _lazy("e.g. Kickoff call"),
            }
        ),
    )
    sample_id = forms.CharField(
        required=False,
        label=_lazy("Sample ID"),
        max_length=255,
        widget=forms.TextInput(
            attrs={
                "class": "mep-input",
                "placeholder": _lazy("Optional — defaults from title"),
            }
        ),
    )
    enable_diarization = forms.BooleanField(
        required=False,
        initial=True,
        label=_lazy("Enable speaker diarization (default on)"),
        widget=forms.CheckboxInput(),
    )

    def __init__(self, *args, user=None, **kwargs):
        self.user = user
        super().__init__(*args, **kwargs)
        self._configure_project_queryset()
        # Django BooleanField with required=False defaults unchecked unless initial
        # is applied when unbound; keep default True for GET renders.
        if not self.is_bound and "enable_diarization" not in self.initial:
            self.initial["enable_diarization"] = True

    def clean_title(self) -> str:
        title = (self.cleaned_data.get("title") or "").strip()
        if not title:
            raise forms.ValidationError(_("Meeting title is required."))
        return title

    def clean_audio(self):
        uploaded = self.cleaned_data["audio"]
        filename = getattr(uploaded, "name", "") or ""
        ext = Path(filename).suffix.lower()
        if ext not in ALLOWED_AUDIO_EXTENSIONS:
            raise forms.ValidationError(
                _("Unsupported file type. Allowed extensions: ")
                + allowed_extensions_label()
            )
        if uploaded.size is not None and uploaded.size <= 0:
            raise forms.ValidationError(_("Audio file is empty."))

        content_type = (getattr(uploaded, "content_type", None) or "").lower()
        # Browsers/OS often report WebM/M4A and video containers as video/* or
        # generic binary; accept those when the extension is already allowed.
        allowed_non_audio = {
            "application/octet-stream",
            "binary/octet-stream",
            "application/mp4",
            "application/ogg",
        }
        if ext == ".webm":
            allowed_non_audio |= {"video/webm"}
        elif ext in {".m4a", ".mp4", ".m4v"}:
            allowed_non_audio |= {"video/mp4"}
        allow_video_mime = ext in EXTRACTABLE_MEDIA_EXTENSIONS or ext in {
            ".webm",
            ".m4a",
        }
        if content_type and not (
            content_type.startswith("audio/")
            or (allow_video_mime and content_type.startswith("video/"))
            or content_type in allowed_non_audio
        ):
            raise forms.ValidationError(
                _("Unexpected content type {content_type}. "
                  "Expected an audio file or a video file with an audio track.").format(
                    content_type=repr(content_type)
                )
            )
        return uploaded

    def clean(self):
        cleaned = super().clean()
        self._require_importable_projects()
        # Checkbox omitted from POST → False; default True only when unbound.
        if "enable_diarization" in cleaned:
            cleaned["enable_diarization"] = bool(cleaned.get("enable_diarization"))
        return cleaned


class TranscriptImportForm(_ImportableProjectFormMixin, forms.Form):
    """Multipart form for importing a Telemost transcript TXT into a project."""

    project = forms.ModelChoiceField(
        queryset=Project.objects.none(),
        empty_label=_lazy("Select a project"),
        widget=forms.Select(attrs={"class": "mep-input"}),
    )
    transcript_file = forms.FileField(
        label=_lazy("Telemost transcript"),
        widget=forms.ClearableFileInput(
            attrs={
                "class": "mep-input",
                "accept": ".txt,text/plain",
            }
        ),
    )
    meeting_title = forms.CharField(
        required=False,
        label=_lazy("Meeting title"),
        max_length=500,
        widget=forms.TextInput(
            attrs={
                "class": "mep-input",
                "placeholder": _lazy("Optional — defaults from file name"),
            }
        ),
    )
    sample_id = forms.CharField(
        required=False,
        label=_lazy("Sample ID"),
        max_length=255,
        widget=forms.TextInput(
            attrs={
                "class": "mep-input",
                "placeholder": _lazy("Optional — defaults from title / file name"),
            }
        ),
    )
    force = forms.BooleanField(
        required=False,
        label=_lazy(
            "Force reimport (destructive): reject active mention review data "
            "and rebuild transcript rows for an existing meeting"
        ),
        widget=forms.CheckboxInput(attrs={"class": "mep-check"}),
    )

    def __init__(self, *args, user=None, **kwargs):
        self.user = user
        super().__init__(*args, **kwargs)
        self._configure_project_queryset()

        self._normalized_transcript: MeetingTranscript | None = None
        self._source_filename = ""
        self._raw_text = ""

    @property
    def normalized_transcript(self) -> MeetingTranscript | None:
        return self._normalized_transcript

    @property
    def source_filename(self) -> str:
        return self._source_filename

    @property
    def raw_text(self) -> str:
        return self._raw_text

    def clean_transcript_file(self):
        uploaded = self.cleaned_data["transcript_file"]
        filename = getattr(uploaded, "name", "") or "upload.txt"
        self._source_filename = filename.split("/")[-1].split("\\")[-1]
        ext = Path(self._source_filename).suffix.lower()
        if ext and ext != ".txt":
            raise forms.ValidationError(
                _("Telemost transcript must be a .txt file.")
            )

        try:
            raw = uploaded.read()
            if isinstance(raw, bytes):
                text = raw.decode("utf-8")
            else:
                text = str(raw)
        except UnicodeDecodeError as exc:
            raise forms.ValidationError(
                _("Telemost transcript must be UTF-8 encoded text.")
            ) from exc
        finally:
            try:
                uploaded.seek(0)
            except Exception:
                pass

        if not text.strip():
            raise forms.ValidationError(_("Telemost transcript file is empty."))

        self._raw_text = text
        try:
            self._normalized_transcript = parse_telemost_txt(
                text,
                source_filename=self._source_filename,
            )
        except TelemostParseError as exc:
            raise forms.ValidationError(str(exc)) from exc

        return uploaded

    def clean(self):
        cleaned = super().clean()
        self._require_importable_projects()
        return cleaned
