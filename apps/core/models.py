import uuid
from django.contrib.auth.models import AbstractBaseUser, BaseUserManager, PermissionsMixin
from django.db import models


class UserManager(BaseUserManager):
    """
    Custom manager for User model where email is the unique identifier
    for authentication instead of usernames.
    """
    def create_user(self, email, password=None, **extra_fields):
        if not email:
            raise ValueError('Email is required')
        email = self.normalize_email(email)
        # self.model refers to the model class this manager is attached to (User)
        user = self.model(email=email, **extra_fields)
        # set_password hashes the raw password for security
        user.set_password(password)
        # using=self._db ensures the user is saved to the correct database (e.g., for multi-db setups)
        user.save(using=self._db)
        return user

    def create_superuser(self, email, password=None, **extra_fields):
        # setdefault ensures these flags are True if not explicitly provided in extra_fields
        extra_fields.setdefault('is_staff', True)
        extra_fields.setdefault('is_superuser', True)
        extra_fields.setdefault('is_active', True)

        if extra_fields.get('is_staff') is not True:
            raise ValueError('Superuser must have is_staff=True')
        if extra_fields.get('is_superuser') is not True:
            raise ValueError('Superuser must have is_superuser=True')

        return self.create_user(email, password, **extra_fields)


class User(AbstractBaseUser, PermissionsMixin):
    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    email = models.EmailField(unique=True)
    full_name = models.TextField(blank=True)
    is_active = models.BooleanField(default=True)
    is_staff = models.BooleanField(default=False)
    is_supervisor = models.BooleanField(default=False)
    is_internal = models.BooleanField(default=False)
    department = models.TextField(blank=True)
    external_refs = models.JSONField(default=dict)
    created_at = models.DateTimeField(auto_now_add=True)

    # Field used as the unique identifier for authentication
    USERNAME_FIELD = 'email'
    # Additional fields required when creating a superuser via createsuperuser command
    REQUIRED_FIELDS = []

    objects = UserManager()

    class Meta:
        # Explicit table name in the database
        db_table = 'users'
        # Human-readable names for the Django admin interface
        verbose_name = 'User'
        verbose_name_plural = 'Users'

    def __str__(self):
        return self.email


class UserSocialAccount(models.Model):
    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    # related_name allows accessing social accounts from User object (e.g., user.social_accounts.all())
    user = models.ForeignKey(User, on_delete=models.CASCADE, related_name='social_accounts')
    provider = models.TextField()  # 'ad', 'google'
    external_id = models.TextField()
    username = models.TextField(blank=True)
    is_verified = models.BooleanField(default=False)
    is_notifications_enabled = models.BooleanField(default=True)
    metadata = models.JSONField(default=dict)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        db_table = 'user_social_accounts'
        # Ensures a unique combination of provider and external ID
        unique_together = ('provider', 'external_id')

    def __str__(self):
        return f'{self.provider}:{self.username}'


class AppRole(models.Model):
    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    code = models.TextField(unique=True)  # 'admin', 'annotator', 'reviewer', 'viewer'
    name = models.TextField()
    description = models.TextField(blank=True)

    class Meta:
        db_table = 'app_roles'

    def __str__(self):
        return self.code


class UserRoleAssignment(models.Model):
    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    # related_name allows accessing role assignments from User object (e.g., user.role_assignments.all())
    user = models.ForeignKey(User, on_delete=models.CASCADE, related_name='role_assignments')
    # related_name allows accessing assignments from AppRole object (e.g., role.user_role_assignments.all())
    role = models.ForeignKey(AppRole, on_delete=models.CASCADE, related_name='user_role_assignments')
    is_active = models.BooleanField(default=True)
    assigned_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        db_table = 'user_role_assignments'
        # Prevents duplicate role assignments for the same user
        unique_together = ('user', 'role')