import csv
import json
from datetime import timedelta

from django.contrib.admin.views.decorators import staff_member_required
from django.http import HttpResponse
from django.shortcuts import render
from django.utils import timezone

from core.models_analytics import PageVisit
from core.services.visit_analytics import VisitAnalyticsService


@staff_member_required
def painel_visitas(request):
    period_key = request.GET.get("days", "30")
    service = VisitAnalyticsService()
    data = service.get_dashboard_data(period_key=period_key)

    context = {
        "period_key": data["period_key"],
        "kpis": data["kpis"],
        "top_pages": data["top_pages"],
        "top_apis": data["top_apis"],
        "top_referers": data["top_referers"],
        "devices": data["devices"],
        "chart_data_json": json.dumps(
            {
                "timeseries": data["timeseries"],
                "devices": data["devices"],
                "top_referers": data["top_referers"],
            },
            ensure_ascii=False,
        ),
    }
    return render(request, "core/analytics_dashboard.html", context)


@staff_member_required
def exportar_visitas_csv(request):
    period_key = request.GET.get("days", "30")
    days_map = {"7": 7, "30": 30, "90": 90, "all": None}
    days = days_map.get(period_key, 30)

    qs = PageVisit.objects.all().order_by("-created_at")
    if days is not None:
        since = timezone.localtime() - timedelta(days=days)
        qs = qs.filter(created_at__gte=since)

    response = HttpResponse(content_type="text/csv; charset=utf-8")
    response["Content-Disposition"] = f'attachment; filename="visitas_{period_key}d.csv"'
    response.write("\ufeff")  # BOM UTF-8 para abertura direta no LibreOffice Calc

    writer = csv.writer(response, delimiter=";")
    writer.writerow(["data_hora", "path", "tipo", "metodo", "dispositivo", "origem", "visitor_hash"])

    for row in qs.iterator(chunk_size=1000):
        dt = timezone.localtime(row.created_at).strftime("%Y-%m-%d %H:%M:%S")
        writer.writerow([
            dt,
            row.path,
            "API" if row.is_api else "Pagina",
            row.method,
            row.device_type,
            row.referer_domain,
            row.visitor_hash[:16],
        ])

    return response
