FROM ubuntu:24.04

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    ca-certificates \
    curl \
    g++ \
    git \
    pkg-config \
    python3 \
    python3-dev \
    python3-venv \
    tmux \
    && rm -rf /var/lib/apt/lists/*

# Install uv globally on /usr/local/bin so non-interactive login shells always resolve it
RUN curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=/usr/local/bin sh

# Install Rust toolchain for compiling official ALE-Bench Rust judges (symlink binaries to /usr/local/bin)
ENV RUSTUP_HOME=/usr/local/rustup \
    CARGO_HOME=/usr/local/cargo
RUN curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --no-modify-path \
    && ln -sf /usr/local/cargo/bin/cargo /usr/local/bin/cargo \
    && ln -sf /usr/local/cargo/bin/rustc /usr/local/bin/rustc \
    && chmod -R a+rX /usr/local/rustup /usr/local/cargo

USER ubuntu
