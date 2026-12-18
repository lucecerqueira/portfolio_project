from django.db import models


class PageVisit(models.Model):
    DEVICE_CHOICES = (
        ("desktop", "Desktop"),
        ("mobile", "Mobile"),
        ("tablet", "Tablet"),
    )

    path = models.CharField(max_length=255, db_index=True)
    visitor_hash = models.CharField(max_length=64, db_index=True)
    referer_domain = models.CharField(max_length=160, default="Acesso direto", db_index=True)
    device_type = models.CharField(max_length=16, choices=DEVICE_CHOICES, default="desktop", db_index=True)
    method = models.CharField(max_length=10, default="GET")
    status_code = models.PositiveSmallIntegerField(default=200)
    is_api = models.BooleanField(default=False, db_index=True)
    created_at = models.DateTimeField(auto_now_add=True, db_index=True)

    class Meta:
        app_label = "core"
        verbose_name = "Visita de Página"
        verbose_name_plural = "Visitas de Páginas"
        ordering = ["-created_at"]
        indexes = [
            models.Index(fields=["created_at", "is_api"]),
            models.Index(fields=["path", "created_at"]),
        ]

    def __str__(self) -> str:
        kind = "API" if self.is_api else "PAGE"
        return f"[{kind}] {self.path} ({self.created_at:%Y-%m-%d %H:%M})"
