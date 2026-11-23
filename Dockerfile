FROM python:3.12-slim

WORKDIR /workspace
COPY pyproject.toml README.md ./
COPY src ./src
COPY examples ./examples
COPY skill ./skill

RUN pip install --no-cache-dir .

ENTRYPOINT ["mas-architect"]
CMD ["--help"]
