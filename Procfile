web: python manage.py migrate && python manage.py collectstatic --noinput && gunicorn --timeout 120 --workers 2 portfolio_project.wsgi:application --bind 0.0.0.0:$PORT
