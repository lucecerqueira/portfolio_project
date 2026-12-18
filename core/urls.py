from django.urls import path
from django.contrib.auth.decorators import login_required
from . import views
from .views_analytics import painel_visitas, exportar_visitas_csv
from .views_topic_gaps import api_pubmed_topic_gaps, api_pubmed_topic_gaps_synthesize
from . import views_genes

urlpatterns = [
    path('painel-visitas/', painel_visitas, name='painel_visitas'),
    path('painel-visitas/exportar-csv/', exportar_visitas_csv, name='exportar_visitas_csv'),
    path('', views.home, name='home'),
    path('projetos/', views.projetos, name='projetos'),
    path('publicacoes/', views.publicacoes, name='publicacoes'),
    path('stack/', views.stack, name='stack'),
    path('contato/', views.contato, name='contato'),
    path('sobre-mim/', login_required(views.sobre_mim), name='sobre_mim'),
    path('blog/', views.blog_lista, name='blog_lista'),
    path('blog/<slug:slug>/', views.blog_detalhe, name='blog_detalhe'),
    path('cadastro/', views.cadastro, name='cadastro'),
    
    # Laboratórios de Engenharia Biomédica e Mineração
    path('laboratorio/dsp-estacao/', views.lab_dsp, name='lab_dsp'),
    path('laboratorio/vcg-3d/', views.lab_vcg, name='lab_vcg'),
    path('laboratorio/duckdb-wasm/', views.lab_pubmed, name='lab_duckdb'),
    path('api/pubmed-topic-gaps/', api_pubmed_topic_gaps, name='api_pubmed_topic_gaps'),
    path('api/pubmed-topic-gaps/synthesize/', api_pubmed_topic_gaps_synthesize, name='api_pubmed_topic_gaps_synthesize'),
    path('api/pubmed-search/', views.pubmed_search_api, name='pubmed_search_api'),
    path('stroop/', views.stroop_test_view, name='stroop_test'),
    path('stroop/submit/', views.stroop_submit_trial, name='stroop_submit'),
    path('stroop/analytics/', views.stroop_analytics_view, name='stroop_analytics'),
    path('solicitar-projeto/', views.solicitar_projeto, name='solicitar_projeto'),

    path("mapa-genes/", views_genes.mapa_genes_view, name="mapa_genes_3d"),
    path("api/mapa-genes/", views_genes.api_mapa_genes, name="api_mapa_genes"),

]
