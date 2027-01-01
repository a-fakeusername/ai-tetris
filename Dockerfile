FROM python:3.12.10-slim
WORKDIR /app
ENV PIP_DISABLE_PIP_VERSION_CHECK=1

# Cache CPU inference separately from the web dependencies.
RUN --mount=type=cache,target=/root/.cache/pip \
    python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.7.0
COPY requirements-server.txt ./
RUN --mount=type=cache,target=/root/.cache/pip \
    python -m pip install -r requirements-server.txt && python -m pip check

# .dockerignore limits this to server files and the selected checkpoints.
COPY . .
EXPOSE 5000
CMD ["python", "server.py", "--models", \
      "models/12-30/ppo_long_temp0.1_best.zip", \
      "models/12-30/ppo_long_temp0.1_explore0.1_best.zip", \
      "models/1-1/ppo_10M_pre10M_fast_temp0.1_explore0.1.zip", \
      "models/1-1/ppo_20M_pre20M_fast_temp0.1_explore0.1.zip"]
