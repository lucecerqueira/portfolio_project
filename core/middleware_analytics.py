from core.services.visit_analytics import VisitTracker


class VisitTrackingMiddleware:
    """Intercepta respostas HTTP 200 válidas e delega o registro ao VisitTracker."""

    def __init__(self, get_response):
        self.get_response = get_response
        self.tracker = VisitTracker()

    def __call__(self, request):
        response = self.get_response(request)
        try:
            self.tracker.record(request, response)
        except Exception:
            # Telemetria nunca deve interromper o fluxo normal da aplicação
            pass
        return response
