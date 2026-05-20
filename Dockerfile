FROM team1417:v1

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV UV_COMPILE_BYTECODE=1

WORKDIR /app

COPY pyproject.toml uv.lock README.md ./
COPY src ./src
COPY submission_main.py docker_entrypoint.sh ./

RUN chmod +x /app/docker_entrypoint.sh \
    && mkdir -p /input /output /logs

ENTRYPOINT ["/app/docker_entrypoint.sh"]
