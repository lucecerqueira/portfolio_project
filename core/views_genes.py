from django.http import JsonResponse
from django.shortcuts import render
from .services.gene_network_service import GeneNetworkService


def mapa_genes_view(request):
    return render(request, "core/mapa_genes_3d.html")


def api_mapa_genes(request):
    query = request.GET.get("q", "endometriosis, preeclampsia")
    keywords = [k.strip() for k in query.split(",") if k.strip()]

    try:
        string_score = int(request.GET.get("string_score", 700))
    except ValueError:
        string_score = 700

    # Coleta o máximo de genes (150 por condição); filtragens finas ocorrem no frontend
    service = GeneNetworkService(max_genes_per_term=150, string_score=string_score)
    data = service.build_graph(keywords)
    return JsonResponse(data)
