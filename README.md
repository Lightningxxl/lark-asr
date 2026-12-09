# lark-asr

Feishu/Lark transcript-first meeting ingestion with local ASR fallback.

The intended flow is:

1. Poll recent Feishu Minutes and VC meeting records on a fixed interval.
2. Optionally ingest NDJSON Feishu events with `lark-asr hook --stdin` for one-off integrations.
3. Resolve `minute_token` from a minutes URL, meeting ID, calendar event ID, Minutes search, or recorded-meeting search result.
4. Prefer Feishu's generated transcript.
5. If Feishu has media but no usable transcript, run a local ASR command on the host.
6. Hand the transcript to Codex inside the knowledgebase repo.

This deliberately uses transcript/media artifacts as the source of truth. When Feishu returns a transcript, the worker checks whether the last transcript timestamp covers enough of the declared or probed media duration. If the transcript appears partial, it downloads the media and falls back to local ASR. If you already know the Feishu quota is exhausted, set `force_local_asr = true` under `[pipeline]` to skip Feishu transcript import and transcribe locally.

## Quick Start

The intended managed deployment is Docker Compose:

```bash
git clone https://github.com/Lightningxxl/lark-asr.git
cd lark-asr
./scripts/bootstrap_docker_project.sh
$EDITOR .env
$EDITOR config/config.toml
./scripts/docker_doctor.sh
docker compose up -d --build
docker compose logs -f
```

The Compose deployment uses:

- `poller`: periodically searches recent user-visible Minutes and VC meeting records, resolves recordings to minute tokens, and enqueues each token once.
- `worker`: resolves transcripts, runs local ASR fallback, and invokes Codex.
- `config/config.toml`: runtime behavior.
- `.env`: host path bindings for auth, knowledgebase, and models.
- `data/`: SQLite state.
- `work/`: job artifacts.

A host-run `systemd --user` deployment is also supported; see the host-run section below.

## Host-Run Fallback

Use this only as a fallback while Docker GPU/runtime/network prerequisites are being fixed:

```bash
git clone https://github.com/Lightningxxl/lark-asr.git
cd lark-asr
cp config/host.example.toml config.toml
$EDITOR config.toml
./bin/lark-asr init --config config.toml
```

The host-run sample config uses these placeholders:

- `lark-cli`: `/path/to/.local/share/mise/installs/node/22.22.2/bin/lark-cli`
- lark-cli config dir: `/path/to/.config/lark-cli`
- Codex shim: `/path/to/.local/share/mise/shims/codex`
- Knowledgebase repo: `/path/to/projects/knowledgebase`
- Node bin path for lark-cli: `/path/to/.local/share/mise/installs/node/22.22.2/bin`

If the knowledgebase repo is not present on the host yet, keep `[codex].enabled = false` until it is cloned there.

If `lark-asr doctor` reports auth failure, rerun `lark-cli auth login` for the config dir before starting the poller. The service intentionally does not store app secrets or refresh tokens itself.

Manual smoke test with an existing minutes URL:

```bash
./bin/lark-asr enqueue --config config.toml \
  --minutes-url 'https://example.feishu.cn/minutes/obcn00000000000000000000' \
  --project-hint demo-project
./bin/lark-asr worker --config config.toml --once
./bin/lark-asr status --config config.toml
```

Run the poller and worker:

```bash
./bin/lark-asr poll --config config.toml
./bin/lark-asr worker --config config.toml
```

## User Services

For host-run deployment, the most direct option is a pair of user-level systemd services. This keeps using the host-installed `lark-cli`, Codex, lark-cli auth config, and GPU environment from `config.toml`.

```bash
./scripts/install_user_services.sh
systemctl --user status lark-asr-poller lark-asr-worker
journalctl --user -u lark-asr-poller -u lark-asr-worker -f
```

Useful overrides:

```bash
LARK_ASR_CONFIG=/path/to/projects/lark-asr/config.toml \
LARK_ASR_WORKER_INTERVAL=20 \
./scripts/install_user_services.sh
```

To remove the services:

```bash
./scripts/uninstall_user_services.sh
```

If services should survive after the SSH login session is gone or after reboot, enable user lingering once on the host:

```bash
sudo loginctl enable-linger user
```

## Docker Compose

The compose file expects only explicit host path bindings from `.env`:

- `LARK_CLI_CONFIG_DIR`
- `CODEX_HOME`
- `SSH_DIR`
- `KNOWLEDGEBASE_DIR`
- `MODELS_DIR`

It does not mount host-installed `lark-cli`, Codex, or Python virtualenvs. The images own those runtimes.

```bash
./scripts/bootstrap_docker_project.sh
./scripts/docker_doctor.sh
docker compose up -d --build
docker compose logs -f
```

For GPU ASR fallback, set `[asr].enabled = true` and point `[asr].command` at the host transcription script. The command receives these placeholders:

- `{media_path}`
- `{job_dir}`
- `{minute_token}`
- `{meeting_id}`
- `{calendar_event_id}`
- `{project_hint}`
- `{knowledgebase_dir}`

The command should write a Markdown transcript under `{job_dir}`. The worker searches `[asr].output_glob`.

When running under Docker Compose, use `/app/scripts/asr_fallback.sh` for the bundled ASR command path. The Docker config uses `/models/whisper-large-v3-ct2-float16`, so `MODELS_DIR` should point to the directory containing that model folder.

The repo includes `scripts/asr_fallback.sh`, which uses bundled helper scripts:

- `transcribe_funasr.py` for FunASR/SenseVoice + VAD + punctuation + CAM++ speaker labels.
- `identify_speakers.py` to conservatively replace anonymous CAM++ clusters with enrolled speaker names.
- `transcribe_faster_whisper.py` for the required Whisper large-v3 text.
- `label_whisper_with_speakers.py` to align word-level turns with FunASR speaker labels.
- `restore_punctuation_funasr.py` to restore Chinese punctuation while preserving English text.

With Whisper enabled (the default), any required ASR, labeling, or enabled
punctuation-stage failure fails the job. Intermediate FunASR output is retained
for diagnosis. An explicit `LARK_ASR_USE_WHISPER=0` selects FunASR-only processing.
Build images with `docker compose build --build-arg VCS_REF=$(git rev-parse HEAD)`;
the image revision is recorded in its OCI label and `/app/REVISION`.

Useful environment knobs for the ASR command:

- `LARK_ASR_PYTHON`
- `LARK_ASR_WHISPER_MODEL`
- `LARK_ASR_WHISPER_MODEL_DIR`
- `LARK_ASR_USE_WHISPER`
- `LARK_ASR_TERMINOLOGY_FILE`
- `LARK_ASR_RESTORE_PUNCTUATION`
- `LARK_ASR_GAP_FALLBACK` (default `1`; bounded FunASR fill for low-volume gaps)
- `LARK_ASR_GAP_FALLBACK_MAX_FRACTION` (default `0.15`)
- `LARK_ASR_DEVICE`
- `LARK_ASR_FUNASR_MODEL`
- `LARK_ASR_FUNASR_DEVICE`
- `LARK_ASR_SPEAKER_PROFILE` (optional private CAM++ profile JSON)
- `LARK_ASR_SPEAKER_ID_DEVICE` (defaults to the FunASR device)
- `LARK_ASR_SPEAKER_ID_THRESHOLD` (defaults to profile calibration)
- `LARK_ASR_SPEAKER_ID_MARGIN` (defaults to profile calibration)
- `LARK_ASR_SPEAKER_MAX_GAP_MS` (default `1200`)
- `LARK_ASR_SPEAKER_MAX_SEGMENT_MS` (default `30000`)
- `LARK_ASR_SPEAKER_MAX_SEGMENT_CHARS` (default `180`)

The ASR pipeline uses confirmed terminology from a knowledgebase
Markdown file. Pass
`--terminology-file {knowledgebase_dir}/company/ASR热词库.md` to
`asr_fallback.sh`, or set `LARK_ASR_TERMINOLOGY_FILE`. The file must contain an
`## 已确认热词` Markdown table with `标准写法` and `常见误识别` columns. Whisper
receives canonical spellings through its `hotwords` decoding argument. The
preceding FunASR transcript selects terms whose standard spelling or recorded
alias occurs in this meeting. Complete names are selected in table order within
a 200-token budget measured by the model
tokenizer; metadata records the prompt and any omitted names. Confirmed aliases
are then replaced with their standard spellings before speaker labeling and
punctuation restoration. Candidate terms remain available only to the Codex
archive step; incorrect aliases are used only for output normalization.
The glossary can grow independently of the decoder's token budget.
Whisper timestamps are checked against the FunASR speech timeline. The wrapper
tries hinted decoding and one same-model retry without hints, then keeps the
attempt with the higher speech coverage. Gaps are repaired in bounded windows,
but a repair is accepted only when its text has no repetition or known
hallucination patterns, overlaps the local FunASR text, and covers enough of the
gap. Remaining low-volume gaps can be filled from FunASR text when
`LARK_ASR_GAP_FALLBACK=1`; the total fill is capped by
`LARK_ASR_GAP_FALLBACK_MAX_FRACTION` (default 15%). The transcript marks
`funasr_gap_fill` segments and records the filled windows in metadata. A gap or
empty transcript still fails the task when the cap is exceeded or fallback is
disabled. Metadata records the attempted hints, the accepted decode, speech
coverage, gap repair, and gap fallback.

The wrapper passes the FunASR text as `--terminology-context` to the Whisper
script. Without context or matching terms, decoding receives no hints and output
normalization still uses the confirmed table. This avoids injecting unrelated
names from the entire knowledgebase into every recording.

Before an ASR command referencing `{knowledgebase_dir}` runs, the worker syncs
the clean knowledgebase checkout from origin. Sync failures stop the task before
ASR. Standalone script callers supply their own current terminology file.

Speaker-labeled Whisper segments are merged only within the configured gap,
duration, and character limits. These caps preserve readable sentence groups
when diarization assigns a long stretch of audio to one speaker.

When `LARK_ASR_SPEAKER_PROFILE` is configured, the pipeline compares all eligible
4–12 second chunks with the enrolled profiles. A name requires accepted,
overlapping evidence covering at least 80% of that segment. Unknown or conflicting
evidence keeps the original `SPEAKER_XX` label; cluster summaries are diagnostic.
Word timestamps preserve speaker changes within Whisper segments when their
text matches the timestamped words. Ambiguous alignment stays `UNKNOWN`.
Store profiles under the mounted data directory,
for example `/data/speaker-profiles/team.json`; voice embeddings are private
runtime data and are not committed to Git.

Docker should reuse the model files via `MODELS_DIR`; do not mount a host virtualenv.

The ASR requirements pin UMAP to the version verified with FunASR's tensor
embeddings. Before deploying an ASR image, exercise the long-recording clustering
branch (2,048 or more embeddings) as well as a real recording:

```bash
docker compose run --rm -T --no-deps -e NUMBA_NUM_THREADS=4 \
  --entrypoint python worker - < tests/test_asr_runtime.py
```

See `docs/docker-runbook.md` for the Docker deployment sequence.

## Codex Step

Set `[codex].enabled = true` after confirming the transcript path looks right.

With `auto_kb_write = false`, Codex runs in read-only mode and produces an import plan. With `auto_kb_write = true`, Codex can edit the knowledgebase repo directly.

The prompt defines Codex as a meeting archive maintainer. It reads `AGENTS.md`
and repository context for classification, formatting, terminology, and evidence,
while its write set is limited to one ASR archive, the ASR terminology table,
and the relevant process, decision, and current-status records. Deliverables and
other knowledgebase files remain read-only during ASR jobs.
Reprocessing updates the existing same-source archive and its affected linked
records, preserving unrelated manual edits and avoiding duplicate meeting entries.

The knowledgebase path should be a real git repo. For write runs, `lark-asr`
treats Git publication as part of the pipeline: it syncs the knowledgebase
before Codex runs, lets Codex edit and commit, then commits any remaining Codex
changes, rebases on `origin/<branch>`, and pushes. A push or rebase failure
leaves the job failed with git artifacts under the job `codex/git/` directory.
Mount `SSH_DIR` so the worker has the GitHub key needed for that push; the
compose file binds it to both the Codex `HOME` path and the container user's
OpenSSH path.

## Useful Commands

```bash
./bin/lark-asr status --config config.toml
./bin/lark-asr logs minute:obcn00000000000000000000 --config config.toml
./bin/lark-asr poll --config config.toml --once
./bin/lark-asr worker --config config.toml --once
```
