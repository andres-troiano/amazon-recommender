FROM python:3.11-slim

# --- Python & uv runtime settings ---
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_PROJECT_ENVIRONMENT=/opt/venv

WORKDIR /app

# --- System dependencies ---
# Java (required by PySpark 4.0.1; not managed by uv) + build tools + git
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    bash \
    coreutils \
    git \
    openjdk-21-jre-headless \
    && ARCH="$(dpkg --print-architecture)" \
    && ln -sfn "/usr/lib/jvm/java-21-openjdk-${ARCH}" /usr/lib/jvm/java-21-openjdk \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

# --- Java environment variables ---
ENV JAVA_HOME=/usr/lib/jvm/java-21-openjdk
ENV PATH="/opt/venv/bin:${JAVA_HOME}/bin:${PATH}"

# --- uv package manager ---
COPY --from=ghcr.io/astral-sh/uv:0.9.27 /uv /uvx /usr/local/bin/

# --- Python dependencies (installed to /opt/venv outside bind-mounted /app) ---
COPY pyproject.toml uv.lock .python-version README.md /app/
COPY src /app/src
RUN uv sync --frozen --no-cache

# Register Jupyter kernel so VS Code auto-detects it
RUN /opt/venv/bin/python -m ipykernel install --name amazon-recommender --display-name "Amazon Recommender (Docker)"

# --- Default command (keep container running in dev) ---
CMD ["tail", "-f", "/dev/null"]
