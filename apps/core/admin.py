from django.contrib import admin
from django.contrib.auth.admin import UserAdmin
from .models import User, UserSocialAccount, AppRole, UserRoleAssignment

class UserSocialAccountInline(admin.TabularInline):
    model = UserSocialAccount
    extra = 0

class UserRoleAssignmentInline(admin.TabularInline):
    model = UserRoleAssignment
    extra = 0

@admin.register(User)
class CustomUserAdmin(UserAdmin):
    model = User
    ordering = ('email',)
    list_display = ('email', 'full_name', 'is_staff', 'is_superuser', 'is_active')
    list_filter = ('is_staff', 'is_superuser', 'is_active', 'is_internal')
    search_fields = ('email', 'full_name')
    inlines = [UserSocialAccountInline, UserRoleAssignmentInline]

    fieldsets = (
        (None, {'fields': ('email', 'password')}),
        ('Personal info', {'fields': ('full_name', 'department', 'external_refs')}),
        ('Permissions', {
            'fields': (
                'is_active',
                'is_staff',
                'is_superuser',
                'is_supervisor',
                'is_internal',
                'groups',
                'user_permissions',
            )
        }),
        ('Important dates', {'fields': ('last_login', 'created_at')}),
    )
    readonly_fields = ('created_at', 'last_login')
    add_fieldsets = (
        (None, {
            'classes': ('wide',),
            'fields': ('email', 'password1', 'password2', 'is_staff', 'is_superuser'),
        }),
    )

@admin.register(AppRole)
class AppRoleAdmin(admin.ModelAdmin):
    list_display = ('code', 'name')
    search_fields = ('code', 'name')

@admin.register(UserRoleAssignment)
class UserRoleAssignmentAdmin(admin.ModelAdmin):
    list_display = ('user', 'role', 'is_active', 'assigned_at')
    list_filter = ('role', 'is_active')
    search_fields = ('user__email', 'role__name')
