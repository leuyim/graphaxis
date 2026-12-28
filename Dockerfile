# Multi-stage production Dockerfile for GraphAxis Web Studio & OpenAI Drop-In API
# Compatible out-of-the-box with Hugging Face Spaces (Docker SDK, port 7860, non-root)

FROM python:3.12-slim AS builder

ENV DEBIAN_FRONTEND=noninteractive \
    CARGO_HOME=/usr/local/cargo \
    RUSTUP_HOME=/usr/local/rustup \
    PATH="/usr/local/cargo/bin:${PATH}"

RUN apt-get update && apt-get install -y --no-install-recommends \
      curl ca-certificates build-essential pkg-config \
    && rm -rf /var/lib/apt/lists/*

RUN curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs \
    | sh -s -- -y --profile minimal --default-toolchain stable

WORKDIR /build
COPY Cargo.toml Cargo.lock pyproject.toml README.md LICENSE ./
COPY crates ./crates
COPY python ./python

RUN pip install --no-cache-dir --upgrade pip maturin \
    && CARGO_BUILD_JOBS=4 maturin build --release --out /wheels --compatibility off

FROM python:3.12-slim AS runtime

LABEL org.opencontainers.image.title="GraphAxis" \
      org.opencontainers.image.description="Zero-diffusion Cartesian graphics engine for LLMs by Dim Works" \
      org.opencontainers.image.url="https://www.dimworks.org" \
      org.opencontainers.image.source="https://github.com/leuyim/graphaxis" \
      org.opencontainers.image.licenses="MIT"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    GRAPHAXIS_DEVICE=cpu \
    PORT=7860

RUN useradd --create-home --uid 1000 --shell /usr/sbin/nologin graphaxis

COPY --from=builder /wheels/*.whl /tmp/
RUN pip install --no-cache-dir /tmp/*.whl \
    && pip install --no-cache-dir "qdrant-client>=1.11" "fastapi>=0.115" "uvicorn>=0.30" "httpx>=0.27" "python-multipart>=0.0.9" \
    && rm -rf /tmp/*.whl

USER graphaxis
WORKDIR /home/graphaxis/app
RUN mkdir -p /home/graphaxis/app/.memory

EXPOSE 7860

CMD ["sh", "-c", "graphaxis serve --host 0.0.0.0 --port ${PORT:-7860} --device ${GRAPHAXIS_DEVICE:-cpu} --memory-path /home/graphaxis/app/.memory"]
