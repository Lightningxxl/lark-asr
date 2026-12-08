from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import json
from pathlib import Path
import re
import shlex
import subprocess
import time
from typing import Any

from .config import Config
from .lark import (
    LarkClient,
    extract_minute_token_from_result,
    iter_json_items,
    json_from_stdout,
    write_command_artifacts,
)
from .store import Job, Store
from .timeutil import after_duration, now_iso


TEXT_EXTENSIONS = {".md", ".txt", ".srt", ".vtt"}
MEDIA_EXTENSIONS = {".m4a", ".mp3", ".wav", ".aac", ".flac", ".mp4", ".mov", ".mkv"}
GIT_NETWORK_RETRY_DELAYS = (2, 5, 10, 20)
GIT_NETWORK_ERROR_MARKERS = (
    "connection closed",
    "connection refused",
    "connection reset",
    "could not resolve host",
    "kex_exchange_identification",
    "remote end hung up unexpectedly",
    "ssl_error_syscall",
    "timed out",
)
ASR_GPU_RETRY_DELAY = "5m"
ASR_GPU_ERROR_MARKERS = (
    "cuda failed with error no cuda-capable device is detected",
    "failed to initialize nvml",
    "no cuda gpus are available",
)


@dataclass(frozen=True)
class TranscriptCoverage:
    coverage_seconds: float | None
    duration_seconds: float | None
    coverage_ratio: float | None
    minimum_ratio: float

    @property
    def is_partial(self) -> bool:
        return self.coverage_ratio is not None and self.coverage_ratio < self.minimum_ratio

    def log_payload(self) -> dict[str, Any]:
        return {
            "coverage_seconds": self.coverage_seconds,
            "duration_seconds": self.duration_seconds,
            "coverage_ratio": self.coverage_ratio,
            "minimum_ratio": self.minimum_ratio,
            "is_partial": self.is_partial,
        }


class Pipeline:
    def __init__(self, config: Config, store: Store):
        self.config = config
        self.store = store
        self.lark = LarkClient(config)

    def process_due_once(self, limit: int = 5) -> int:
        jobs = self.store.due_jobs(limit=limit)
        for job in jobs:
            self.process_job(job)
        return len(jobs)

    def process_job(self, job: Job) -> None:
        self.store.update(job.id, increment_attempts=True, last_error="")
        job = self.store.get(job.id) or job
        try:
            self._process_job(job)
        except Exception as exc:  # noqa: BLE001 - keep worker alive around one bad job.
            self.store.update(job.id, status="failed", last_error=str(exc))
            self.store.log(job.id, "error", "job failed with unhandled exception", {"error": str(exc)})

    def _process_job(self, job: Job) -> None:
        job_dir = self.job_dir(job)
        job_dir.mkdir(parents=True, exist_ok=True)
        self.store.log(job.id, "info", "processing job", {"status": job.status})

        if not job.minute_token and (job.meeting_id or job.calendar_event_id):
            job = self.resolve_minute_token(job, job_dir)

        if (
            job.transcript_path
            and Path(job.transcript_path).exists()
            and not self.config.pipeline.force_local_asr
        ):
            self.run_codex_or_complete(job, Path(job.transcript_path))
            return

        media_for_asr: Path | None = None
        transcript_was_partial = False
        if (
            self.config.pipeline.transcript_first
            and job.minute_token
            and not self.config.pipeline.force_local_asr
        ):
            transcript = self.fetch_feishu_transcript(job, job_dir)
            if transcript:
                coverage = transcript_coverage(
                    transcript,
                    minimum_ratio=self.config.pipeline.minimum_transcript_coverage_ratio,
                )
                if (
                    self.config.pipeline.partial_transcript_fallback
                    and coverage.duration_seconds is None
                    and coverage.coverage_seconds is not None
                    and self.config.pipeline.probe_media_duration_for_transcript_check
                    and self.config.pipeline.local_asr_fallback
                ):
                    media_for_asr = Path(job.media_path) if job.media_path else self.download_media(job, job_dir)
                    if media_for_asr and media_for_asr.exists():
                        self.store.update(job.id, media_path=str(media_for_asr))
                        coverage = transcript_coverage(
                            transcript,
                            minimum_ratio=self.config.pipeline.minimum_transcript_coverage_ratio,
                            duration_seconds=media_duration_seconds(media_for_asr),
                        )

                if self.config.pipeline.partial_transcript_fallback and coverage.is_partial:
                    transcript_was_partial = True
                    self.store.log(
                        job.id,
                        "warning",
                        "Feishu transcript appears partial; falling back to local ASR",
                        {"path": str(transcript), **coverage.log_payload()},
                    )
                else:
                    self.store.update(job.id, transcript_path=str(transcript))
                    job = self.store.get(job.id) or job
                    self.run_codex_or_complete(job, transcript)
                    return
            if not transcript_was_partial and self.should_wait_for_transcript(job):
                self.schedule_transcript_retry(job)
                return
        elif self.config.pipeline.force_local_asr:
            self.store.log(job.id, "info", "force_local_asr enabled; skipping Feishu transcript")

        if self.config.pipeline.local_asr_fallback:
            media = media_for_asr or (Path(job.media_path) if job.media_path else self.download_media(job, job_dir))
            if media and media.exists():
                self.store.update(job.id, media_path=str(media))
                duration_seconds = media_duration_seconds(media)
                minimum_duration = self.config.pipeline.minimum_media_duration_seconds
                if (
                    duration_seconds is not None
                    and minimum_duration > 0
                    and duration_seconds < minimum_duration
                ):
                    self.store.update(
                        job.id,
                        status="completed_no_content",
                        media_path=str(media),
                        last_error="",
                    )
                    self.store.log(
                        job.id,
                        "info",
                        "media is too short to contain a meeting; completed without ASR",
                        {
                            "path": str(media),
                            "duration_seconds": duration_seconds,
                            "minimum_duration_seconds": minimum_duration,
                        },
                    )
                    return
                transcript = self.run_asr(job, media, job_dir)
                if transcript:
                    self.store.update(job.id, transcript_path=str(transcript))
                    job = self.store.get(job.id) or job
                    self.run_codex_or_complete(job, transcript)
                    return
                return

        self.store.update(job.id, status="needs_audio", last_error="no transcript or downloadable media")
        self.store.log(job.id, "warning", "job needs audio")

    def resolve_minute_token(self, job: Job, job_dir: Path) -> Job:
        result = self.lark.recording(
            meeting_id=job.meeting_id,
            calendar_event_id=job.calendar_event_id,
            cwd=job_dir,
        )
        write_command_artifacts(result, job_dir / "recording", "recording")
        token = extract_minute_token_from_result(result)
        if token:
            self.store.update(job.id, minute_token=token)
            self.store.log(job.id, "info", "resolved minute token", {"minute_token": token})
            return self.store.get(job.id) or job
        self.store.log(
            job.id,
            "warning",
            "minute token not resolved",
            {"returncode": result.returncode, "stderr": result.stderr[-1000:]},
        )
        return job

    def fetch_feishu_transcript(self, job: Job, job_dir: Path) -> Path | None:
        notes_dir = job_dir / "feishu_notes"
        result = self.lark.notes(job.minute_token, notes_dir)
        write_command_artifacts(result, notes_dir, "notes")
        transcript = find_best_text_file(notes_dir, self.config.pipeline.minimum_transcript_chars)
        if transcript:
            self.store.log(job.id, "info", "found Feishu transcript artifact", {"path": str(transcript)})
            return transcript

        extracted = extract_transcript_from_json_artifacts(
            notes_dir,
            json_from_stdout(result),
            self.config.pipeline.minimum_transcript_chars,
        )
        if extracted:
            self.store.log(job.id, "info", "extracted Feishu transcript from JSON", {"path": str(extracted)})
            return extracted

        self.store.log(
            job.id,
            "info",
            "Feishu transcript not available yet",
            {"returncode": result.returncode, "stderr": result.stderr[-1000:]},
        )
        return None

    def should_wait_for_transcript(self, job: Job) -> bool:
        return job.retry_index < len(self.config.pipeline.resolve_retries)

    def schedule_transcript_retry(self, job: Job) -> None:
        delay = self.config.pipeline.resolve_retries[job.retry_index]
        self.store.update(
            job.id,
            status="waiting_transcript",
            not_before=after_duration(delay),
            retry_index=job.retry_index + 1,
        )
        self.store.log(job.id, "info", "scheduled transcript retry", {"delay": delay})

    def download_media(self, job: Job, job_dir: Path) -> Path | None:
        if not job.minute_token:
            return None
        media_dir = job_dir / "media"
        result = self.lark.download_media(job.minute_token, media_dir / "recording.m4a")
        write_command_artifacts(result, media_dir, "download")
        media = find_media_file(media_dir)
        if media:
            self.store.log(job.id, "info", "downloaded media", {"path": str(media)})
            return media
        self.store.log(
            job.id,
            "warning",
            "media download did not produce a media file",
            {"returncode": result.returncode, "stderr": result.stderr[-1000:]},
        )
        return None

    def run_asr(self, job: Job, media_path: Path, job_dir: Path) -> Path | None:
        if not self.config.asr.enabled or not self.config.asr.command.strip():
            self.store.update(job.id, status="needs_asr", last_error="ASR command is not enabled")
            self.store.log(job.id, "warning", "ASR fallback is needed but disabled")
            return None

        if "{knowledgebase_dir}" in self.config.asr.command:
            sync_dir = job_dir / "asr"
            sync_dir.mkdir(parents=True, exist_ok=True)
            if not self.prepare_knowledgebase_git(job, sync_dir, phase="ASR"):
                return None

        self.store.update(job.id, status="running_asr")
        command = format_template(
            self.config.asr.command,
            job=job,
            job_dir=job_dir,
            media_path=media_path,
            transcript_path="",
            config=self.config,
            shell_quote=True,
        )
        asr_dir = job_dir / "asr"
        asr_dir.mkdir(parents=True, exist_ok=True)
        (asr_dir / "command.sh").write_text(command, encoding="utf-8")
        completed = subprocess.run(
            command,
            shell=True,
            cwd=job_dir,
            env=self.lark.env(),
            text=True,
            capture_output=True,
            check=False,
        )
        (asr_dir / "stdout.log").write_text(completed.stdout, encoding="utf-8")
        (asr_dir / "stderr.log").write_text(completed.stderr, encoding="utf-8")
        if completed.returncode != 0:
            if is_transient_asr_gpu_error(completed):
                self.store.update(
                    job.id,
                    status="needs_asr",
                    not_before=after_duration(ASR_GPU_RETRY_DELAY),
                    last_error="ASR GPU runtime unavailable; retry scheduled",
                )
                self.store.log(
                    job.id,
                    "warning",
                    "ASR GPU runtime unavailable; retry scheduled",
                    {
                        "delay": ASR_GPU_RETRY_DELAY,
                        "returncode": completed.returncode,
                        "stderr": completed.stderr[-1000:],
                    },
                )
                return None
            self.store.update(
                job.id,
                status="failed",
                last_error=f"ASR command failed with exit code {completed.returncode}",
            )
            self.store.log(
                job.id,
                "error",
                "ASR command failed",
                {"returncode": completed.returncode, "stderr": completed.stderr[-1000:]},
            )
            return None
        transcript = transcript_path_from_stdout(
            completed.stdout,
            job_dir,
            self.config.pipeline.minimum_transcript_chars,
        )
        if not transcript:
            transcript = find_best_text_file(
                job_dir,
                self.config.pipeline.minimum_transcript_chars,
                pattern=self.config.asr.output_glob,
            )
        if not transcript:
            self.store.update(job.id, status="failed", last_error="ASR command produced no transcript")
            self.store.log(job.id, "error", "ASR produced no transcript")
            return None
        self.store.log(job.id, "info", "ASR transcript produced", {"path": str(transcript)})
        return transcript

    def run_codex_or_complete(self, job: Job, transcript_path: Path) -> None:
        if not self.config.codex.enabled:
            self.store.update(job.id, status="completed", transcript_path=str(transcript_path))
            self.store.log(job.id, "info", "completed without Codex step")
            return

        self.store.update(job.id, status="running_codex")
        job_dir = self.job_dir(job)
        prompt = format_template(
            self.config.codex.prompt_template,
            job=job,
            job_dir=job_dir,
            media_path=Path(job.media_path) if job.media_path else Path(""),
            transcript_path=transcript_path,
            config=self.config,
        )
        prompt += (
            "\n\n同源归档规则：先按来源音频路径、minute_token 和任务 ID 查找已有归档。"
            "同一来源已有归档时，更新原文件中的完整转写正文、模型与来源校核信息；"
            "根据新转写修订关联记录，保留无关人工修改，并避免重复新增同场过程或决策条目。"
        )
        archive_target = job.metadata.get("reprocess_archive")
        if archive_target:
            target = (self.config.paths.knowledgebase_dir / archive_target).resolve()
            relative = target.relative_to(self.config.paths.knowledgebase_dir.resolve())
            if "records/asr-recordings/" not in relative.as_posix() or not target.is_file():
                raise ValueError("reprocess_archive must identify an existing ASR archive")
            prompt += f"\n本次重处理的指定归档：{relative.as_posix()}。将本次转写更新到该文件。"
        if not self.config.pipeline.auto_kb_write:
            prompt += (
                "\n\n当前配置 auto_kb_write=false。请只输出计划和建议修改，"
                "不要写入或修改知识库文件。"
            )
        codex_dir = job_dir / "codex"
        codex_dir.mkdir(parents=True, exist_ok=True)
        (codex_dir / "prompt.md").write_text(prompt, encoding="utf-8")

        if self.config.pipeline.auto_kb_write and not self.prepare_knowledgebase_git(job, codex_dir):
            return

        sandbox = "danger-full-access" if self.config.pipeline.auto_kb_write else "read-only"
        command = [
            self.config.codex.cmd,
            "exec",
            "-C",
            str(self.config.paths.knowledgebase_dir),
            "--add-dir",
            str(job_dir),
            "--skip-git-repo-check",
        ]
        if self.config.pipeline.auto_kb_write:
            command.append("--dangerously-bypass-approvals-and-sandbox")
        else:
            command.extend(["--sandbox", sandbox])
        if self.config.codex.model:
            command.extend(["-m", self.config.codex.model])
        if self.config.codex.reasoning_effort:
            command.extend(["-c", f"model_reasoning_effort={self.config.codex.reasoning_effort}"])
        if self.config.codex.extra_args:
            command.extend(shlex.split(self.config.codex.extra_args))
        command.append(prompt)

        completed = subprocess.run(
            command,
            cwd=self.config.paths.knowledgebase_dir,
            env=self.lark.env(),
            stdin=subprocess.DEVNULL,
            text=True,
            capture_output=True,
            check=False,
        )
        (codex_dir / "stdout.log").write_text(completed.stdout, encoding="utf-8")
        (codex_dir / "stderr.log").write_text(completed.stderr, encoding="utf-8")
        (codex_dir / "command.json").write_text(
            json.dumps(command, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        if completed.returncode != 0:
            self.store.update(
                job.id,
                status="failed",
                last_error=f"Codex command failed with exit code {completed.returncode}",
            )
            self.store.log(
                job.id,
                "error",
                "Codex command failed",
                {"returncode": completed.returncode, "stderr": completed.stderr[-1000:]},
            )
            return
        if self.config.pipeline.auto_kb_write and not self.finalize_knowledgebase_git(job, codex_dir):
            return
        self.store.update(job.id, status="completed", transcript_path=str(transcript_path))
        self.store.log(job.id, "info", "completed Codex step")

    def job_dir(self, job: Job) -> Path:
        return self.config.paths.work_dir / sanitize_filename(job.id)

    def prepare_knowledgebase_git(self, job: Job, codex_dir: Path, phase: str = "Codex") -> bool:
        branch = self.knowledgebase_branch(job, codex_dir)
        if not branch:
            return False
        if not self.ensure_clean_knowledgebase(job, codex_dir, f"before {phase}"):
            return False
        if not self.run_git_or_fail(job, codex_dir, f"fetch-before-{phase.lower()}", ["fetch", "origin"]):
            return False
        if not self.run_git_or_fail(
            job,
            codex_dir,
            f"rebase-before-{phase.lower()}",
            ["rebase", f"origin/{branch}"],
        ):
            return False
        self.store.log(job.id, "info", f"knowledgebase git synced before {phase}", {"branch": branch})
        return True

    def finalize_knowledgebase_git(self, job: Job, codex_dir: Path) -> bool:
        branch = self.knowledgebase_branch(job, codex_dir)
        if not branch:
            return False

        status = self.run_git(codex_dir, "status-after-codex", ["status", "--porcelain"])
        if status.returncode != 0:
            self.fail_git_step(job, "git status after Codex failed", status)
            return False
        if status.stdout.strip():
            if not self.run_git_or_fail(job, codex_dir, "add-codex-changes", ["add", "-A"]):
                return False
            if not self.run_git_or_fail(
                job,
                codex_dir,
                "commit-codex-changes",
                [
                    "commit",
                    "-m",
                    "docs(asr): import meeting transcript",
                    "-m",
                    f"Source job: {job.id}",
                ],
            ):
                return False

        if not self.ensure_clean_knowledgebase(job, codex_dir, "before push"):
            return False
        if not self.run_git_or_fail(job, codex_dir, "fetch-before-push", ["fetch", "origin"]):
            return False
        if not self.run_git_or_fail(
            job,
            codex_dir,
            "rebase-before-push",
            ["rebase", f"origin/{branch}"],
        ):
            return False
        if not self.run_git_or_fail(
            job,
            codex_dir,
            "push-knowledgebase",
            ["push", "origin", branch],
        ):
            return False
        if not self.ensure_clean_knowledgebase(job, codex_dir, "after push"):
            return False
        self.store.log(job.id, "info", "knowledgebase git pushed", {"branch": branch})
        return True

    def knowledgebase_branch(self, job: Job, codex_dir: Path) -> str:
        repo = self.run_git(codex_dir, "rev-parse-work-tree", ["rev-parse", "--is-inside-work-tree"])
        if repo.returncode != 0 or repo.stdout.strip() != "true":
            self.fail_git_step(job, "knowledgebase path is not a git repo", repo)
            return ""
        branch = self.run_git(codex_dir, "rev-parse-branch", ["rev-parse", "--abbrev-ref", "HEAD"])
        value = branch.stdout.strip()
        if branch.returncode != 0 or not value or value == "HEAD":
            self.fail_git_step(job, "knowledgebase git branch is not usable", branch)
            return ""
        return value

    def ensure_clean_knowledgebase(self, job: Job, codex_dir: Path, phase: str) -> bool:
        status = self.run_git(codex_dir, f"status-{sanitize_filename(phase)}", ["status", "--porcelain"])
        if status.returncode != 0:
            self.fail_git_step(job, f"git status failed {phase}", status)
            return False
        if status.stdout.strip():
            self.store.update(
                job.id,
                status="failed",
                last_error=f"knowledgebase has uncommitted changes {phase}",
            )
            self.store.log(
                job.id,
                "error",
                "knowledgebase has uncommitted changes",
                {"phase": phase, "status": status.stdout[-2000:]},
            )
            return False
        return True

    def run_git_or_fail(
        self,
        job: Job,
        codex_dir: Path,
        label: str,
        args: list[str],
    ) -> bool:
        result = self.run_git(codex_dir, label, args)
        if result.returncode == 0:
            return True
        if args and args[0] in {"fetch", "push"} and is_transient_git_network_error(result):
            for attempt, delay in enumerate(GIT_NETWORK_RETRY_DELAYS, start=2):
                self.store.log(
                    job.id,
                    "warning",
                    "retrying transient git network failure",
                    {"label": label, "attempt": attempt, "delay_seconds": delay},
                )
                time.sleep(delay)
                result = self.run_git(codex_dir, f"{label}-retry-{attempt}", args)
                if result.returncode == 0:
                    return True
                if not is_transient_git_network_error(result):
                    break
        self.fail_git_step(job, f"git {label} failed", result)
        return False

    def fail_git_step(self, job: Job, message: str, result: subprocess.CompletedProcess[str]) -> None:
        self.store.update(job.id, status="failed", last_error=message)
        self.store.log(
            job.id,
            "error",
            message,
            {
                "returncode": result.returncode,
                "stdout": result.stdout[-1000:],
                "stderr": result.stderr[-1000:],
            },
        )

    def run_git(
        self,
        codex_dir: Path,
        label: str,
        args: list[str],
    ) -> subprocess.CompletedProcess[str]:
        git_dir = codex_dir / "git"
        git_dir.mkdir(parents=True, exist_ok=True)
        index = len(list(git_dir.glob("*.command.json"))) + 1
        stem = f"{index:02d}-{sanitize_filename(label)}"
        command = ["git", *args]
        completed = subprocess.run(
            command,
            cwd=self.config.paths.knowledgebase_dir,
            env=self.lark.env(),
            stdin=subprocess.DEVNULL,
            text=True,
            capture_output=True,
            check=False,
        )
        (git_dir / f"{stem}.stdout.log").write_text(completed.stdout, encoding="utf-8")
        (git_dir / f"{stem}.stderr.log").write_text(completed.stderr, encoding="utf-8")
        (git_dir / f"{stem}.command.json").write_text(
            json.dumps(command, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return completed


def is_transient_git_network_error(result: subprocess.CompletedProcess[str]) -> bool:
    detail = f"{result.stdout}\n{result.stderr}".lower()
    return any(marker in detail for marker in GIT_NETWORK_ERROR_MARKERS)


def is_transient_asr_gpu_error(result: subprocess.CompletedProcess[str]) -> bool:
    detail = f"{result.stdout}\n{result.stderr}".lower()
    return any(marker in detail for marker in ASR_GPU_ERROR_MARKERS)


def find_best_text_file(base: Path, minimum_chars: int, pattern: str = "**/*") -> Path | None:
    candidates: list[tuple[int, float, Path]] = []
    for path in base.glob(pattern):
        if not path.is_file() or path.suffix.lower() not in TEXT_EXTENSIONS:
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        score = len(re.sub(r"\s+", "", text))
        if score >= minimum_chars:
            candidates.append((score, path.stat().st_mtime, path))
    if not candidates:
        return None
    candidates.sort(reverse=True)
    return candidates[0][2]


def transcript_path_from_stdout(stdout: str, job_dir: Path, minimum_chars: int) -> Path | None:
    for line in reversed(stdout.splitlines()):
        value = line.strip()
        if not value:
            continue
        path = Path(value)
        if not path.is_absolute():
            path = job_dir / path
        if usable_text_file(path, minimum_chars):
            return path
    return None


def usable_text_file(path: Path, minimum_chars: int) -> bool:
    if not path.is_file() or path.suffix.lower() not in TEXT_EXTENSIONS:
        return False
    try:
        text = path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return False
    return len(re.sub(r"\s+", "", text)) >= minimum_chars


def find_media_file(base: Path) -> Path | None:
    candidates = [
        path
        for path in base.rglob("*")
        if path.is_file() and path.suffix.lower() in MEDIA_EXTENSIONS and path.stat().st_size > 0
    ]
    if not candidates:
        return None
    candidates.sort(key=lambda item: item.stat().st_mtime, reverse=True)
    return candidates[0]


def transcript_coverage(
    transcript_path: Path,
    *,
    minimum_ratio: float,
    duration_seconds: float | None = None,
) -> TranscriptCoverage:
    try:
        text = transcript_path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        text = ""
    coverage = max_relative_timestamp_seconds(text)
    duration = duration_seconds if duration_seconds is not None else declared_duration_seconds(text)
    ratio = None
    if coverage is not None and duration and duration > 0:
        ratio = min(coverage / duration, 1.0)
    return TranscriptCoverage(
        coverage_seconds=coverage,
        duration_seconds=duration,
        coverage_ratio=ratio,
        minimum_ratio=minimum_ratio,
    )


def max_relative_timestamp_seconds(text: str) -> float | None:
    values: list[float] = []
    for match in re.finditer(r"(?<!\d)(\d{1,2}):([0-5]\d):([0-5]\d)(?:\.(\d+))?(?!\d)", text):
        hours = int(match.group(1))
        if hours >= 8:
            continue
        millis = float(f"0.{match.group(4)}") if match.group(4) else 0.0
        values.append((hours * 3600) + (int(match.group(2)) * 60) + int(match.group(3)) + millis)
    return max(values) if values else None


def declared_duration_seconds(text: str) -> float | None:
    match = re.search(r"(\d{1,4})\s*分钟(?:\s*(\d{1,2}(?:\.\d+)?)\s*秒)?", text)
    if match:
        return (int(match.group(1)) * 60) + float(match.group(2) or 0)
    match = re.search(r"(\d{1,4})\s*m(?:in)?\s*(\d{1,2}(?:\.\d+)?)?\s*s?", text, re.IGNORECASE)
    if match:
        return (int(match.group(1)) * 60) + float(match.group(2) or 0)
    return None


def media_duration_seconds(media_path: Path) -> float | None:
    try:
        completed = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                str(media_path),
            ],
            text=True,
            capture_output=True,
            check=False,
        )
    except FileNotFoundError:
        return None
    if completed.returncode != 0:
        return None
    try:
        return float(completed.stdout.strip())
    except ValueError:
        return None


def extract_transcript_from_json_artifacts(
    notes_dir: Path,
    stdout_json: Any | None,
    minimum_chars: int,
) -> Path | None:
    documents: list[Any] = []
    if stdout_json is not None:
        documents.append(stdout_json)
    for path in notes_dir.rglob("*.json"):
        try:
            documents.append(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, json.JSONDecodeError):
            continue

    chunks: OrderedDict[str, None] = OrderedDict()
    for document in documents:
        for key, value in iter_json_items(document):
            if not isinstance(value, str):
                continue
            normalized = "".join(ch for ch in key.lower() if ch.isalnum())
            if normalized in {"text", "content", "sentence", "summary", "title"} or len(value) > 40:
                cleaned = value.strip()
                if cleaned:
                    chunks[cleaned] = None

    text = "\n\n".join(chunks.keys())
    if len(re.sub(r"\s+", "", text)) < minimum_chars:
        return None
    output = notes_dir / "feishu_transcript.extracted.md"
    output.write_text(text + "\n", encoding="utf-8")
    return output


def format_template(
    template: str,
    *,
    job: Job,
    job_dir: Path,
    media_path: Path,
    transcript_path: Path | str,
    config: Config,
    shell_quote: bool = False,
) -> str:
    values = {
        "job_id": job.id,
        "job_dir": str(job_dir),
        "minute_token": job.minute_token,
        "meeting_id": job.meeting_id,
        "calendar_event_id": job.calendar_event_id,
        "project_hint": job.project_hint,
        "media_path": str(media_path),
        "transcript_path": str(transcript_path),
        "knowledgebase_dir": str(config.paths.knowledgebase_dir),
        "now": now_iso(),
    }
    if shell_quote:
        values = {key: shlex.quote(value) for key, value in values.items()}
    return template.format_map(DefaultDict(values))


def sanitize_filename(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("_") or "job"


class DefaultDict(dict[str, str]):
    def __missing__(self, key: str) -> str:
        return ""
