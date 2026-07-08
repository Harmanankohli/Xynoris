FROM python:3.11-slim

WORKDIR /app

COPY pyproject.toml uv.lock ./
COPY docs/ docs/
COPY mkdocs.yml .

RUN pip install --no-cache-dir mkdocs-material "mkdocs-material[imaging]" \
    mkdocs-awesome-pages-plugin mkdocs-minify-plugin mkdocs-glightbox \
    pymdown-extensions \
 && mkdocs build

COPY app.py .
COPY app.yaml .

EXPOSE 8000

CMD ["python", "app.py"]
