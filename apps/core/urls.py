from django.urls import path

from apps.core import views

app_name = "core"

urlpatterns = [
    path("upload/", views.upload_meeting, name="upload_meeting"),
]
