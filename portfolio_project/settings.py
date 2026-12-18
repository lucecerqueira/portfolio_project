"""
Django settings for portfolio_project project.
Configurado para desenvolvimento local e producao (Render, Fly.io, Cloud Run).
"""

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

SECRET_KEY = os.environ.get(
    "DJANGO_SECRET_KEY",
    "django-insecure-6up*9u3c17cdmh9q!32eib06s@4hpe%x^n8d=9ojx2j*f&_72y"
)

DEBUG = os.environ.get("DEBUG", "True").lower() in ("true", "1", "yes")

ALLOWED_HOSTS = ["localhost", "127.0.0.1", ".onrender.com", ".fly.dev"]
custom_hosts = os.environ.get("ALLOWED_HOSTS")
if custom_hosts:
    ALLOWED_HOSTS.extend([h.strip() for h in custom_hosts.split(",") if h.strip()])

INSTALLED_APPS = [
    "django.contrib.admin",
    "django.contrib.auth",
    "django.contrib.contenttypes",
    "django.contrib.sessions",
    "django.contrib.messages",
    "django.contrib.staticfiles",
    "core",
]

MIDDLEWARE = [
    "django.middleware.security.SecurityMiddleware",
    "whitenoise.middleware.WhiteNoiseMiddleware",
    "django.contrib.sessions.middleware.SessionMiddleware",
    "django.middleware.common.CommonMiddleware",
    "django.middleware.csrf.CsrfViewMiddleware",
    "django.contrib.auth.middleware.AuthenticationMiddleware",
    'core.middleware_analytics.VisitTrackingMiddleware',
    "django.contrib.messages.middleware.MessageMiddleware",
    "django.middleware.clickjacking.XFrameOptionsMiddleware",
]

ROOT_URLCONF = "portfolio_project.urls"

TEMPLATES = [
    {
        "BACKEND": "django.template.backends.django.DjangoTemplates",
        "DIRS": [],
        "APP_DIRS": True,
        "OPTIONS": {
            "context_processors": [
                "django.template.context_processors.request",
                "django.contrib.auth.context_processors.auth",
                "django.contrib.messages.context_processors.messages",
            ],
        },
    },
]

WSGI_APPLICATION = "portfolio_project.wsgi.application"

DATABASES = {
    "default": {
        "ENGINE": "django.db.backends.sqlite3",
        "NAME": BASE_DIR / "db.sqlite3",
    }
}

AUTH_PASSWORD_VALIDATORS = [
    {"NAME": "django.contrib.auth.password_validation.UserAttributeSimilarityValidator"},
    {"NAME": "django.contrib.auth.password_validation.MinimumLengthValidator"},
    {"NAME": "django.contrib.auth.password_validation.CommonPasswordValidator"},
    {"NAME": "django.contrib.auth.password_validation.NumericPasswordValidator"},
]

LANGUAGE_CODE = "pt-br"
TIME_ZONE = "America/Sao_Paulo"
USE_I18N = True
USE_TZ = True

STATIC_URL = "/static/"
STATIC_ROOT = BASE_DIR / "staticfiles"
STATICFILES_STORAGE = "whitenoise.storage.CompressedManifestStaticFilesStorage"

LOGIN_REDIRECT_URL = "blog_lista"
LOGOUT_REDIRECT_URL = "home"
LOGIN_URL = "login"

MEDIA_URL = "/media/"
MEDIA_ROOT = BASE_DIR / "media"

# --- Configuracao de Dominios de Producao (Render, Railway e Registro.br) ---
ALLOWED_HOSTS = [
    '127.0.0.1',
    'localhost',
    'lucenildo.com.br',
    'www.lucenildo.com.br',
    'lab.lucenildo.com.br',
    'lucenildocerqueira.com.br',
    'www.lucenildocerqueira.com.br',
    '.onrender.com',
    '.up.railway.app',
]

CSRF_TRUSTED_ORIGINS = [
    'https://lucenildo.com.br',
    'https://www.lucenildo.com.br',
    'https://lab.lucenildo.com.br',
    'https://lucenildocerqueira.com.br',
    'https://www.lucenildocerqueira.com.br',
    'https://*.onrender.com',
    'https://*.up.railway.app',
]

SECURE_PROXY_SSL_HEADER = ('HTTP_X_FORWARDED_PROTO', 'https')
