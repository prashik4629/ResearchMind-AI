FROM python:3.12-slim
WORKDIR /app
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv
COPY pyproject.toml README.md ./
ENV UV_PYTHON=3.12
RUN uv sync --no-dev
COPY src src
COPY data data
COPY streamlit_app.py api.py main.py ./
EXPOSE 8501
CMD ["uv","run","--no-sync","streamlit","run","streamlit_app.py","--server.address=0.0.0.0"]
