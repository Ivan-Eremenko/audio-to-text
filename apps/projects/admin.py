from django.contrib import admin
from .models import Project, ProjectMemberRole, ProjectMembership

class ProjectMembershipInline(admin.TabularInline):
    model = ProjectMembership
    extra = 0

@admin.register(Project)
class ProjectAdmin(admin.ModelAdmin):
    list_display = ('name', 'status', 'created_at')
    list_filter = ('status',)
    search_fields = ('name',)
    inlines = [ProjectMembershipInline]

@admin.register(ProjectMemberRole)
class ProjectMemberRoleAdmin(admin.ModelAdmin):
    list_display = ('project', 'code', 'name')
    list_filter = ('project',)
    search_fields = ('code', 'name')

@admin.register(ProjectMembership)
class ProjectMembershipAdmin(admin.ModelAdmin):
    list_display = ('project', 'user', 'role', 'is_project_manager', 'is_internal')
    list_filter = ('project', 'role', 'is_project_manager', 'is_internal')
    search_fields = ('user__email', 'display_name')
