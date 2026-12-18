from django.contrib import admin
from .models import PostBlog, SolicitacaoProjeto

@admin.register(PostBlog)
class PostBlogAdmin(admin.ModelAdmin):
    list_display = ('titulo', 'data_publicacao')
    prepopulated_fields = {'slug': ('titulo',)}

@admin.register(SolicitacaoProjeto)
class SolicitacaoProjetoAdmin(admin.ModelAdmin):
    list_display = ('cliente_nome', 'cliente_email', 'criado_em')
    search_fields = ('cliente_nome', 'cliente_email')
    readonly_fields = ('criado_em',)


# === Registro somente leitura de visitas ===
from .models_analytics import PageVisit as _PageVisit


@admin.register(_PageVisit)
class PageVisitAdmin(admin.ModelAdmin):
    list_display = ("created_at", "path", "is_api", "device_type", "referer_domain", "method", "status_code")
    list_filter = ("is_api", "device_type", "method", "created_at")
    search_fields = ("path", "referer_domain", "visitor_hash")
    readonly_fields = ("path", "visitor_hash", "referer_domain", "device_type", "method", "status_code", "is_api", "created_at")
    date_hierarchy = "created_at"

    def has_add_permission(self, request):
        return False

    def has_change_permission(self, request, obj=None):
        return False
