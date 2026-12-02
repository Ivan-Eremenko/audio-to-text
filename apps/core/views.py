from django.contrib import messages
from django.contrib.auth.decorators import login_required
from django.shortcuts import redirect, render
from django.urls import reverse
from django.utils.translation import gettext as _
from django.utils.translation import ngettext

from apps.core.forms import AudioUploadForm, CreateProjectForm, TranscriptImportForm
from apps.meetings.audio_upload import AudioUploadError, create_meeting_stub_from_audio
from apps.meetings.importers import (
    TranscriptImportError,
    TranscriptReimportBlockedError,
    import_transcript,
)
from apps.projects.permissions import get_importable_projects
from apps.projects.services import ProjectCreateError, create_project_for_user


@login_required
def upload_meeting(request):
    create_form = CreateProjectForm()
    audio_form = AudioUploadForm(user=request.user)
    form = TranscriptImportForm(user=request.user)

    if request.method == "POST" and "create_project" in request.POST:
        create_form = CreateProjectForm(request.POST)
        if create_form.is_valid():
            try:
                project = create_project_for_user(
                    request.user,
                    name=create_form.cleaned_data["name"],
                    description=create_form.cleaned_data.get("description") or "",
                )
            except ProjectCreateError as exc:
                create_form.add_error(None, str(exc))
            else:
                messages.success(
                    request,
                    _(
                        "Project created: {name}. "
                        "You are the project manager and can upload audio "
                        "or import transcripts."
                    ).format(name=project.name),
                )
                return redirect(
                    f"{reverse('core:upload_meeting')}?project={project.id}"
                )
    elif request.method == "POST" and "upload_audio" in request.POST:
        audio_form = AudioUploadForm(
            request.POST, request.FILES, user=request.user
        )
        if audio_form.is_valid():
            sample_id = (audio_form.cleaned_data.get("sample_id") or "").strip() or None
            try:
                meeting = create_meeting_stub_from_audio(
                    project=audio_form.cleaned_data["project"],
                    title=audio_form.cleaned_data["title"],
                    uploaded_file=audio_form.cleaned_data["audio"],
                    sample_id=sample_id,
                    enable_diarization=bool(
                        audio_form.cleaned_data.get("enable_diarization")
                    ),
                )
            except AudioUploadError as exc:
                audio_form.add_error("audio", str(exc))
            else:
                messages.success(
                    request,
                    _(
                        "Meeting created: {title}. Audio stored. "
                        "Next: Run ASR on the meeting page."
                    ).format(title=meeting.title),
                )
                return redirect(reverse("meetings:detail", args=[meeting.id]))
    elif request.method == "POST" and "import_transcript" in request.POST:
        form = TranscriptImportForm(request.POST, request.FILES, user=request.user)
        if form.is_valid():
            transcript = form.normalized_transcript
            assert transcript is not None
            meeting_title = (form.cleaned_data.get("meeting_title") or "").strip() or None
            sample_id = (form.cleaned_data.get("sample_id") or "").strip() or None
            try:
                result = import_transcript(
                    transcript,
                    project=form.cleaned_data["project"],
                    meeting_title=meeting_title,
                    sample_id=sample_id,
                    source_path="",
                    telemost_text=form.raw_text,
                    force=bool(form.cleaned_data.get("force")),
                )
            except TranscriptReimportBlockedError as exc:
                form.add_error(
                    None,
                    (
                        f"{exc} "
                        + _(
                            "Check Force reimport to replace the existing transcript "
                            "and reject active review mentions."
                        )
                    ),
                )
            except TranscriptImportError as exc:
                form.add_error(None, str(exc))
            else:
                action = _("created") if result.created else _("updated")
                messages.success(
                    request,
                    _(
                        "Transcript {action}: {title} "
                        "({segments} segments, {turns} turns, {speakers} speakers). "
                        "NER status is pending — next step: Pipeline / Run NER."
                    ).format(
                        action=action,
                        title=result.meeting.title,
                        segments=result.segments_created,
                        turns=result.turns_created,
                        speakers=result.speakers_created,
                    ),
                )
                return redirect(
                    reverse("meetings:detail", args=[result.meeting.id])
                )
    else:
        selected_project = request.GET.get("project")
        if selected_project:
            audio_form = AudioUploadForm(
                user=request.user,
                initial={"project": selected_project},
            )
            form = TranscriptImportForm(
                user=request.user,
                initial={"project": selected_project},
            )

    return render(
        request,
        "core/upload_meeting.html",
        {
            "audio_form": audio_form,
            "form": form,
            "create_form": create_form,
            "can_import": get_importable_projects(request.user).exists(),
        },
    )
