from django.urls import path

from apps.projects import views

app_name = "projects"

urlpatterns = [
    path("<uuid:project_id>/team/", views.project_team, name="team"),
    path(
        "<uuid:project_id>/team/<uuid:membership_id>/meetings/",
        views.member_meetings,
        name="member_meetings",
    ),
]
