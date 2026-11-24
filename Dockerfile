FROM python:3.12-slim

RUN useradd --create-home --uid 10001 masuser
WORKDIR /workspace
COPY --chown=masuser:masuser pyproject.toml README.md ./
COPY --chown=masuser:masuser src ./src
COPY --chown=masuser:masuser examples ./examples
COPY --chown=masuser:masuser skill ./skill

RUN pip install --no-cache-dir .

USER masuser
ENTRYPOINT ["mas-architect"]
CMD ["--help"]
