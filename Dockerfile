FROM python:3.11-slim
WORKDIR /srv/drumtrace
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 DRUMTRACE_DATA=/records DRUMTRACE_PORT=8080 OPENBLAS_NUM_THREADS=1
COPY requirements.lock .
COPY .wheelhouse /opt/drumtrace-wheels
RUN if [ -n "$(find /opt/drumtrace-wheels -name '*.whl' -print -quit)" ]; then \
      python -m pip install --no-index --find-links=/opt/drumtrace-wheels -r requirements.lock; \
    else python -m pip install --no-cache-dir -r requirements.lock; fi
COPY drumtrace drumtrace
COPY static static
COPY demo demo
EXPOSE 8080
VOLUME ["/records"]
CMD ["python", "-m", "drumtrace.web"]
