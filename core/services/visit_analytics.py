import hashlib
import re
from datetime import timedelta
from urllib.parse import urlparse

from django.conf import settings
from django.db.models import Count
from django.db.models.functions import TruncDate
from django.utils import timezone

from core.models_analytics import PageVisit


class VisitTracker:
    """Filtra ruído/bots, anonimiza o visitante (LGPD) e registra acessos relevantes."""

    IGNORED_PREFIXES = (
        "/static/",
        "/media/",
        "/admin/",
        "/painel-visitas/",
        "/favicon",
        "/robots.txt",
        "/sitemap",
        "/__debug__/",
    )

    IGNORED_EXTENSIONS = (
        ".css", ".js", ".map", ".png", ".jpg", ".jpeg", ".gif", ".svg", ".ico",
        ".webp", ".woff", ".woff2", ".ttf", ".wasm", ".php", ".env", ".xml", ".txt",
    )

    SCANNER_PATTERNS = re.compile(
        r"(wp-login|wp-admin|wp-content|xmlrpc|phpmyadmin|\.git/|\.well-known|cgi-bin)",
        re.IGNORECASE,
    )

    BOT_UA_REGEX = re.compile(
        r"(bot|crawl|spider|slurp|mediapartners|headless|phantom|selenium|playwright|"
        r"curl|wget|python-requests|python-urllib|httpx|aiohttp|scrapy|postman|"
        r"uptime|monitor|pingdom|healthcheck|go-http-client|java/|apache-httpclient|"
        r"facebookexternalhit|whatsapp|telegrambot|discordbot|linkedinbot|twitterbot)",
        re.IGNORECASE,
    )

    TABLET_UA_REGEX = re.compile(r"(ipad|tablet|kindle|playbook|silk)", re.IGNORECASE)
    MOBILE_UA_REGEX = re.compile(r"(mobi|android|iphone|ipod|blackberry|opera mini|iemobile)", re.IGNORECASE)

    TRACKED_API_PREFIXES = (
        "/api/pubmed-search",
        "/api/pubmed-topic-gaps",
    )

    def should_track(self, request, response) -> tuple[bool, bool]:
        if response.status_code != 200:
            return False, False

        path = (request.path or "").strip()
        if not path:
            return False, False

        lower_path = path.lower()
        if any(lower_path.startswith(prefix) for prefix in self.IGNORED_PREFIXES):
            return False, False

        if any(lower_path.endswith(ext) for ext in self.IGNORED_EXTENSIONS):
            return False, False

        if self.SCANNER_PATTERNS.search(lower_path):
            return False, False

        # Não contabiliza acessos da própria conta staff/admin logada
        user = getattr(request, "user", None)
        if user is not None and getattr(user, "is_authenticated", False) and getattr(user, "is_staff", False):
            return False, False

        ua = request.META.get("HTTP_USER_AGENT", "").strip()
        if not ua or self.BOT_UA_REGEX.search(ua):
            return False, False

        is_api = any(lower_path.startswith(prefix) for prefix in self.TRACKED_API_PREFIXES)
        if is_api:
            return request.method in ("GET", "POST"), True

        if request.method != "GET":
            return False, False

        content_type = response.get("Content-Type", "").lower()
        if "text/html" not in content_type:
            return False, False

        return True, False

    def record(self, request, response) -> None:
        track, is_api = self.should_track(request, response)
        if not track:
            return

        ip = self._extract_client_ip(request)
        ua = request.META.get("HTTP_USER_AGENT", "")
        visitor_hash = self._build_daily_hash(ip, ua)
        device_type = self._classify_device(ua)
        referer_domain = self._extract_referer_domain(request)

        PageVisit.objects.create(
            path=request.path[:255],
            visitor_hash=visitor_hash,
            referer_domain=referer_domain[:160],
            device_type=device_type,
            method=request.method[:10],
            status_code=response.status_code,
            is_api=is_api,
        )

    @staticmethod
    def _extract_client_ip(request) -> str:
        xff = request.META.get("HTTP_X_FORWARDED_FOR", "")
        if xff:
            return xff.split(",")[0].strip()
        return request.META.get("REMOTE_ADDR", "0.0.0.0").strip()

    @staticmethod
    def _build_daily_hash(ip: str, ua: str) -> str:
        day_str = timezone.localdate().isoformat()
        salt = getattr(settings, "SECRET_KEY", "analytics-salt")[:32]
        raw = f"{ip}|{ua[:160]}|{day_str}|{salt}".encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    def _classify_device(self, ua: str) -> str:
        if self.TABLET_UA_REGEX.search(ua):
            return "tablet"
        if self.MOBILE_UA_REGEX.search(ua):
            return "mobile"
        return "desktop"

    @staticmethod
    def _extract_referer_domain(request) -> str:
        referer = request.META.get("HTTP_REFERER", "").strip()
        if not referer:
            return "Acesso direto"
        try:
            parsed = urlparse(referer)
            host = (parsed.netloc or "").lower().removeprefix("www.")
            current_host = (request.get_host() or "").split(":")[0].lower().removeprefix("www.")
            if not host or host == current_host:
                return "Navegação interna"
            return host
        except Exception:
            return "Acesso direto"


class VisitAnalyticsService:
    """Agrega KPIs, séries temporais, rankings de páginas, APIs, origens e dispositivos."""

    VALID_PERIODS = {
        "7": 7,
        "30": 30,
        "90": 90,
        "all": None,
    }

    def get_dashboard_data(self, period_key: str = "30") -> dict:
        key = period_key if period_key in self.VALID_PERIODS else "30"
        days = self.VALID_PERIODS[key]

        now = timezone.localtime()
        today_start = now.replace(hour=0, minute=0, second=0, microsecond=0)

        all_pages = PageVisit.objects.filter(is_api=False)
        all_apis = PageVisit.objects.filter(is_api=True)

        if days is not None:
            since = today_start - timedelta(days=days - 1)
            period_pages = all_pages.filter(created_at__gte=since)
            period_apis = all_apis.filter(created_at__gte=since)
        else:
            since = None
            period_pages = all_pages
            period_apis = all_apis

        # KPIs rápidos
        today_views = all_pages.filter(created_at__gte=today_start).count()
        today_unique = all_pages.filter(created_at__gte=today_start).values("visitor_hash").distinct().count()

        period_views = period_pages.count()
        period_unique = period_pages.values("visitor_hash").distinct().count()
        period_api_calls = period_apis.count()
        total_historical_views = all_pages.count()

        # Engajamento no laboratório PubMed
        lab_views = period_pages.filter(path__icontains="/laboratorio/duckdb-wasm").count()
        lab_engagement_pct = round((period_api_calls / lab_views) * 100, 1) if lab_views > 0 else 0.0

        # Série diária preenchida (inclusive dias sem visitas)
        daily_rows = (
            period_pages.annotate(day=TruncDate("created_at"))
            .values("day")
            .annotate(
                total_views=Count("id"),
                unique_visitors=Count("visitor_hash", distinct=True),
            )
            .order_by("day")
        )
        daily_map = {row["day"]: row for row in daily_rows if row["day"] is not None}

        if days is not None:
            start_day = (today_start - timedelta(days=days - 1)).date()
        elif daily_map:
            start_day = min(daily_map.keys())
        else:
            start_day = today_start.date()
        end_day = today_start.date()

        dates_iso = []
        dates_br = []
        views_series = []
        unique_series = []

        cursor = start_day
        while cursor <= end_day:
            row = daily_map.get(cursor)
            dates_iso.append(cursor.isoformat())
            dates_br.append(cursor.strftime("%d/%m"))
            views_series.append(int(row["total_views"]) if row else 0)
            unique_series.append(int(row["unique_visitors"]) if row else 0)
            cursor += timedelta(days=1)

        # Rankings
        top_pages = list(
            period_pages.values("path")
            .annotate(
                views=Count("id"),
                unique=Count("visitor_hash", distinct=True),
            )
            .order_by("-views")[:15]
        )

        top_apis = list(
            period_apis.values("path", "method")
            .annotate(
                calls=Count("id"),
                unique=Count("visitor_hash", distinct=True),
            )
            .order_by("-calls")[:10]
        )

        top_referers = list(
            period_pages.values("referer_domain")
            .annotate(
                views=Count("id"),
                unique=Count("visitor_hash", distinct=True),
            )
            .order_by("-views")[:10]
        )

        device_rows = list(
            period_pages.values("device_type")
            .annotate(views=Count("id"))
            .order_by("-views")
        )
        device_labels_map = {"desktop": "Desktop", "mobile": "Mobile", "tablet": "Tablet"}
        devices = [
            {
                "key": r["device_type"],
                "label": device_labels_map.get(r["device_type"], r["device_type"]),
                "views": int(r["views"]),
                "pct": round((r["views"] / period_views) * 100, 1) if period_views > 0 else 0.0,
            }
            for r in device_rows
        ]

        return {
            "period_key": key,
            "period_days": days,
            "kpis": {
                "today_views": today_views,
                "today_unique": today_unique,
                "period_views": period_views,
                "period_unique": period_unique,
                "period_api_calls": period_api_calls,
                "total_historical_views": total_historical_views,
                "lab_views": lab_views,
                "lab_engagement_pct": lab_engagement_pct,
            },
            "timeseries": {
                "dates_iso": dates_iso,
                "dates_br": dates_br,
                "views": views_series,
                "unique": unique_series,
            },
            "top_pages": top_pages,
            "top_apis": top_apis,
            "top_referers": top_referers,
            "devices": devices,
        }
