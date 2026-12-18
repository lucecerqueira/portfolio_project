import json
import time
from django.http import JsonResponse
from django.views.decorators.http import require_POST
from .services.europe_pmc_fetcher import ArticleDeduplicator, EuropePMCFetcher
from .services.topic_gap_analyzer import (
    LocalOllamaSynthesizer,
    PubMedAbstractFetcher,
    PubMedTopicGapAnalyzer,
)


@require_POST
def api_pubmed_topic_gaps(request):
    """Etapa 1 (rápida): busca PubMed e/ou Europe PMC, deduplica priorizando acesso simples e modela tópicos."""
    try:
        payload = json.loads(request.body.decode("utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError):
        return JsonResponse({"error": "Payload JSON inválido."}, status=400)

    pmids = payload.get("pmids", [])
    query = str(payload.get("query", "")).strip()[:200]
    n_topics = max(3, min(int(payload.get("n_topics", 5)), 10))
    source_mode = str(payload.get("source_mode", "combined")).strip().lower()
    if source_mode not in ("pubmed", "combined", "europepmc"):
        source_mode = "combined"

    if source_mode == "pubmed" and not pmids:
        return JsonResponse(
            {"error": "Nenhum PMID detectado na página atual. Execute uma busca primeiro."},
            status=400,
        )
    if source_mode == "europepmc" and not query:
        return JsonResponse(
            {"error": "Digite um termo de busca na página para consultar o Europe PMC."},
            status=400,
        )

    try:
        t0 = time.perf_counter()
        raw_articles: list[dict] = []
        fetch_cached = True

        if source_mode in ("pubmed", "combined") and pmids:
            pm_fetcher = PubMedAbstractFetcher()
            pm_articles, pm_cached = pm_fetcher.fetch_by_pmids(pmids)
            for a in pm_articles:
                a["provider"] = "PubMed"
            raw_articles.extend(pm_articles)
            fetch_cached = fetch_cached and pm_cached

        if source_mode in ("europepmc", "combined") and query:
            epmc_fetcher = EuropePMCFetcher()
            epmc_limit = max(len(pmids), 40) if pmids else 40
            epmc_articles, epmc_cached = epmc_fetcher.search(query, limit=epmc_limit)
            raw_articles.extend(epmc_articles)
            fetch_cached = fetch_cached and epmc_cached

        deduplicator = ArticleDeduplicator()
        articles, source_stats = deduplicator.deduplicate(raw_articles)
        source_stats["mode"] = source_mode
        fetch_ms = (time.perf_counter() - t0) * 1000.0

        analyzer = PubMedTopicGapAnalyzer(n_topics=n_topics)
        result = analyzer.analyze(
            articles,
            query=query,
            fetch_ms=fetch_ms,
            fetch_cached=fetch_cached,
        )
        result["source_stats"] = source_stats
        return JsonResponse(result, status=200)
    except Exception as exc:
        return JsonResponse(
            {"error": f"Falha ao processar modelagem de tópicos: {str(exc)}"},
            status=500,
        )


@require_POST
def api_pubmed_topic_gaps_synthesize(request):
    """Etapa 2 (assíncrona): refina a interpretação geral via Ollama local sem bloquear a UI."""
    try:
        payload = json.loads(request.body.decode("utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError):
        return JsonResponse({"error": "Payload JSON inválido."}, status=400)

    synthesis_payload = payload.get("synthesis_payload")
    if not isinstance(synthesis_payload, dict):
        return JsonResponse({"error": "Dados de síntese ausentes."}, status=400)

    synthesizer = LocalOllamaSynthesizer()
    refined, engine_label, elapsed_ms = synthesizer.synthesize(synthesis_payload)

    return JsonResponse(
        {
            "refined": refined is not None,
            "general_interpretation": refined,
            "synthesis_engine": engine_label,
            "synthesis_ms": elapsed_ms,
        },
        status=200,
    )
