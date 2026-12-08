# Docker Runbook

## Goal

The desired deployment is:

```bash
cp .env.example .env
./scripts/bootstrap_docker_project.sh
docker compose up -d --build
```

The containers should own the application runtime. Host paths are only for:

- Lark CLI auth state
- Lark CLI encrypted secret data
- Codex auth/config state
- knowledgebase repository
- model cache
- persistent `data/` and `work/`

## Layout

- `compose.yaml`: Docker-first poller and worker services.
- `Dockerfile`: lightweight app image with Python, `lark-cli`, and Codex CLI.
- `docker/Dockerfile.asr`: GPU worker image with app runtime plus ASR dependencies. It defaults to the same Debian/Node base as the app image and uses CUDA-enabled Python wheels to avoid pulling a large NVIDIA CUDA base image on slow Docker Hub paths.
- `docker/Dockerfile.codex-overlay`: application maintenance image layered on an existing worker runtime. It reuses installed ASR/CUDA dependencies, checks their pinned versions offline, and replaces the application source. An explicit `CODEX_CLI_VERSION` also upgrades Codex. It clears inherited Compose service labels from runtime snapshots.
- `config/docker.example.toml`: container paths and commands.
- `.env.example`: host path bindings and image pins.
- `scripts/bootstrap_docker_project.sh`: creates local config/data/work folders.
- `scripts/docker_doctor.sh`: checks Docker, GPU runtime, path bindings, and compose config.
- `scripts/gpu_watchdog.sh`: recreates the worker when the host GPU is healthy but the
  container GPU runtime is stale.
- `scripts/install_gpu_watchdog.sh`: installs the per-minute user-level systemd timer.
- Optional `LARK_ASR_HTTP_PROXY`, `LARK_ASR_HTTPS_PROXY`, and
  `LARK_ASR_ALL_PROXY` values pass an egress proxy only to the worker runtime.

## Host Prerequisites

1. Docker and Docker Compose.
2. NVIDIA Container Toolkit configured for Docker.
3. Reachable image registries or a configured Docker registry mirror/proxy.
4. Existing auth directories:
   - `LARK_CLI_CONFIG_DIR=/path/to/.config/lark-cli`
   - `LARK_CLI_DATA_DIR=/path/to/.local/share`
   - `CODEX_HOME=/path/to/.codex`
   - `SSH_DIR=/path/to/.ssh`
5. Existing knowledgebase:
   - `KNOWLEDGEBASE_DIR=/path/to/projects/knowledgebase`
6. Existing model directory or a populated project `models/` directory:
   - `MODELS_DIR=/path/to/models`

## NVIDIA Runtime

The deployment audit found that Docker does not currently expose the NVIDIA runtime. Per NVIDIA's official container toolkit installation guide, the usual Ubuntu/Debian path is:

```bash
sudo apt-get install -y nvidia-container-toolkit
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker
```

Then verify the runtime is registered:

```bash
docker info | grep -i nvidia
```

Reference: https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html

## Known Host Blockers

- External image/package downloads are slow or unreliable. Keep build mirrors configurable in `.env`; avoid NVIDIA CUDA base images unless the network path is fixed.
- The Docker worker still needs one successful GPU smoke test after the image finishes building.

## Application Upgrade with Existing Dependencies

Use the current worker runtime for code-only releases. The build checks
`requirements-asr.txt` against installed packages and reports any mismatch.
Choose a runtime with the required dependency versions before building.

```bash
docker build --network=none \
  --file docker/Dockerfile.codex-overlay \
  --build-arg ASR_RUNTIME_IMAGE=lark-asr/asr:local \
  --build-arg VCS_REF="$(git rev-parse HEAD)" \
  --tag lark-asr/asr:release \
  .
```

Set `LARK_ASR_ASR_IMAGE=lark-asr/asr:release` in `.env`, run the
long-recording runtime test from the README, and recreate the worker with
`docker compose up -d --no-build worker`.

The base Dockerfiles build fresh runtimes when dependencies change. Their
source revision labels are applied after installation so code-only revisions
preserve the dependency layer cache.

## Codex CLI Upgrade

When the ASR worker image is already healthy and only Codex needs an upgrade,
build a thin overlay instead of rebuilding the CUDA and ASR dependencies:

```bash
docker build \
  --file docker/Dockerfile.codex-overlay \
  --build-arg ASR_RUNTIME_IMAGE=lark-asr/asr:local \
  --build-arg CODEX_CLI_VERSION=0.146.1 \
  --build-arg VCS_REF="$(git rev-parse HEAD)" \
  --tag lark-asr/asr:codex-0.146.1 \
  .
```

Set `LARK_ASR_ASR_IMAGE=lark-asr/asr:codex-0.146.1` in `.env`, then replace
only the worker:

```bash
docker compose up -d --no-build worker
docker compose exec -T worker codex --version
```

The original worker image remains available as the rollback image.

## Migration Sequence

1. Keep host-run services running.
2. On the host, clone this repo as a real git worktree.
3. Run:

   ```bash
   ./scripts/bootstrap_docker_project.sh
   ./scripts/docker_doctor.sh
   docker compose build poller
   docker compose build worker
   ```

4. Run a manual job in the Docker worker against a known minutes URL.
5. Stop host-run systemd services.
6. Start Docker services:

   ```bash
   docker compose up -d
   docker compose logs -f
   ```

7. Keep the host-run config as rollback until at least one transcript-first and one local-ASR fallback job succeed.

## GPU Runtime Recovery

Install the host-side watchdog after the Docker worker passes its GPU smoke test:

```bash
./scripts/install_gpu_watchdog.sh
```

The timer checks the worker every minute. When the host can run `nvidia-smi` and
the worker cannot, it recreates only the worker container and verifies GPU access.
The pipeline schedules CUDA/NVML availability failures for another ASR attempt in
five minutes, allowing the watchdog recovery to complete first.
