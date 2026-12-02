from django.http import HttpResponseNotFound
from django.utils.translation import gettext as _


def page_not_found(request, exception):
    return HttpResponseNotFound(f"<h1>{_('Page not found')}</h1>")