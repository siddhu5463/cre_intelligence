FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir ".[postgres,langfuse,ui]"
COPY agents ./agents
COPY prompts ./prompts
COPY data/sample ./data/sample
COPY scripts ./scripts
COPY ui ./ui
COPY evals ./evals
ENV CRE_AGENTS_DIR=/app/agents CRE_PROMPTS_DIR=/app/prompts CRE_SAMPLE_DIR=/app/data/sample \
    CRE_UPLOAD_DIR=/data/uploads
EXPOSE 8000
CMD ["cre", "api"]
