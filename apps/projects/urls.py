from django.urls import path

from apps.projects import views

app_name = "projects"

urlpatterns = [
    path("analytics/", views.project_analytics, name="analytics_index"),
    path("<uuid:project_id>/team/", views.project_team, name="team"),
    path(
        "<uuid:project_id>/team/<uuid:membership_id>/meetings/",
        views.member_meetings,
        name="member_meetings",
    ),
    path("<uuid:project_id>/analytics/", views.project_analytics, name="analytics"),
]
