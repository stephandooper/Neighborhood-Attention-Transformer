# syntax=docker/dockerfile:1

FROM ghcr.io/astral-sh/uv:0.13.16@sha256:488e75ba65047599c459e8bc42e4c9a9d5038b8ef56e606d0f14db2e73b86aeb AS uv
FROM python:3.14.10-slim-trixie@sha256:080b4f1282edb604b21e61dfca35d1d215ed6cd1c17de27ccfc34e6fadc4ee49

RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential openssh-server \
    && rm -rf /var/lib/apt/lists/* 
    
COPY --from=uv /uv /usr/local/bin/uv

ENV UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    VIRTUAL_ENV=/opt/venv \
    PATH=/opt/venv/bin:$PATH \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility

WORKDIR /workspace
COPY .python-version pyproject.toml uv.lock ./
# The modern dependency group includes Hugging Face Datasets for Parquet input.
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-build --python /usr/local/bin/python3.14

COPY model/ model/
COPY scripts/ scripts/
COPY LICENSE ./

# Keep the UV environment active in login shells that reset PATH.
COPY <<'EOF' /etc/profile.d/nat-venv.sh
export VIRTUAL_ENV=/opt/venv
export UV_PROJECT_ENVIRONMENT=/opt/venv
export PATH="/opt/venv/bin:/usr/local/bin:$PATH"
EOF
