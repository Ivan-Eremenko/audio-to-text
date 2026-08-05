from django.contrib import messages
from django.contrib.auth.decorators import login_required
from django.shortcuts import redirect, render
from django.urls import reverse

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
                    (
                        f"Project created: {project.name}. "
                        "You are the project manager and can upload audio "
                        "or import transcripts."
                    ),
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
                audio_form.add_error(None, str(exc))
            else:
                messages.success(
                    request,
                    (
                        f"Meeting created: {meeting.title}. Audio stored. "
                        "Next: Run ASR on the meeting page."
                    ),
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
                        "Check Force reimport to replace the existing transcript "
                        "and reject active review mentions."
                    ),
                )
            except TranscriptImportError as exc:
                form.add_error(None, str(exc))
            else:
                action = "created" if result.created else "updated"
                messages.success(
                    request,
                    (
                        f"Transcript {action}: {result.meeting.title} "
                        f"({result.segments_created} segments, "
                        f"{result.turns_created} turns, "
                        f"{result.speakers_created} speakers). "
                        "NER status is pending — next step: Pipeline / Run NER."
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
