import json
import os
from pathlib import Path
import subprocess
import tempfile
import textwrap
import unittest
from unittest.mock import patch

from lark_asr.config import AsrConfig, CodexConfig, Config, LarkConfig, PathsConfig, PipelineConfig
from lark_asr.events import seed_from_manual
from lark_asr.pipeline import Pipeline
from lark_asr.store import Store


def git(args: list[str], cwd: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args],
        cwd=cwd,
        text=True,
        capture_output=True,
        check=True,
    )


def configure_git_user(repo: Path) -> None:
    git(["config", "user.name", "Lark ASR Test"], repo)
    git(["config", "user.email", "lark-asr@example.invalid"], repo)


def init_knowledgebase_repo(root: Path) -> Path:
    origin = root / "origin.git"
    git(["init", "--bare", str(origin)], root)

    knowledgebase_dir = root / "kb"
    git(["clone", str(origin), str(knowledgebase_dir)], root)
    configure_git_user(knowledgebase_dir)
    git(["checkout", "-b", "main"], knowledgebase_dir)
    (knowledgebase_dir / "README.md").write_text("knowledgebase\n", encoding="utf-8")
    git(["add", "README.md"], knowledgebase_dir)
    git(["commit", "-m", "docs: init knowledgebase"], knowledgebase_dir)
    git(["push", "-u", "origin", "main"], knowledgebase_dir)
    git(["symbolic-ref", "HEAD", "refs/heads/main"], origin)
    return knowledgebase_dir


class PipelineTest(unittest.TestCase):
    def test_reprocessing_targets_existing_archive_and_preserves_same_source_rule(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = Config(
                paths=PathsConfig(root / "data", root / "work", root / "kb"),
                codex=CodexConfig(enabled=True, reasoning_effort=""),
            )
            config.ensure_dirs()
            relative = "clients/example/records/asr-recordings/meeting.md"
            target = config.paths.knowledgebase_dir / relative
            target.parent.mkdir(parents=True)
            target.write_text("previous archive")
            store = Store(config.db_path)
            try:
                store.init()
                job = store.enqueue_seed(seed_from_manual(media_path=str(root / "audio.opus")))
                store.update(job.id, metadata={"reprocess_archive": relative})
                pipeline = Pipeline(config, store)
                with patch("lark_asr.pipeline.subprocess.run",
                           return_value=subprocess.CompletedProcess([], 0, "", "")) as run:
                    pipeline.run_codex_or_complete(store.get(job.id), root / "transcript.md")
                prompt = run.call_args.args[0][-1]
                self.assertIn(relative, prompt)
                self.assertIn("同源归档规则", prompt)
                self.assertEqual(target.read_text(), "previous archive")
            finally:
                store.close()

    def test_asr_reads_synced_knowledgebase_and_stops_on_dirty_checkout(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            kb = init_knowledgebase_repo(root)
            other = root / "other"
            git(["clone", str(root / "origin.git"), str(other)], root)
            configure_git_user(other)
            (other / "README.md").write_text("latest terminology\n")
            git(["add", "README.md"], other)
            git(["commit", "-m", "update terms"], other)
            git(["push", "origin", "main"], other)
            config = Config(
                paths=PathsConfig(state_dir=root / "data", work_dir=root / "work", knowledgebase_dir=kb),
                pipeline=PipelineConfig(minimum_transcript_chars=1),
                asr=AsrConfig(enabled=True, command="cp {knowledgebase_dir}/README.md {job_dir}/transcript.md", output_glob="transcript.md"),
            )
            config.ensure_dirs()
            store = Store(config.db_path)
            try:
                store.init()
                pipeline = Pipeline(config, store)
                job = store.enqueue_seed(seed_from_manual(media_path=str(root / "audio.opus")))
                job_dir = pipeline.job_dir(job)
                job_dir.mkdir(parents=True)
                result = pipeline.run_asr(job, root / "audio.opus", job_dir)
                self.assertIsNotNone(result)
                self.assertEqual(result.read_text(), "latest terminology\n")
                result.unlink()
                (kb / "README.md").write_text("uncommitted changes\n")
                self.assertIsNone(pipeline.run_asr(job, root / "audio.opus", job_dir))
                self.assertFalse(result.exists())
                self.assertIn("before ASR", store.get(job.id).last_error)
            finally:
                store.close()

    def test_gpu_runtime_failure_schedules_asr_retry(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            media_path = root / "meeting.opus"
            media_path.write_bytes(b"fake audio")
            config = Config(
                paths=PathsConfig(
                    state_dir=root / "data",
                    work_dir=root / "work",
                    knowledgebase_dir=root / "kb",
                ),
                pipeline=PipelineConfig(minimum_media_duration_seconds=0),
                asr=AsrConfig(
                    enabled=True,
                    command="printf 'No CUDA GPUs are available\\n' >&2; exit 1",
                ),
            )
            config.ensure_dirs()
            store = Store(config.db_path)
            try:
                store.init()
                job = store.enqueue_seed(seed_from_manual(media_path=str(media_path)))
                self.assertEqual(Pipeline(config, store).process_due_once(), 1)
                updated = store.get(job.id)
                self.assertIsNotNone(updated)
                assert updated is not None
                self.assertEqual(updated.status, "needs_asr")
                self.assertEqual(
                    updated.last_error,
                    "ASR GPU runtime unavailable; retry scheduled",
                )
                self.assertGreater(updated.not_before, updated.updated_at)
            finally:
                store.close()

    def test_git_fetch_retries_transient_network_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = Config(
                paths=PathsConfig(
                    state_dir=root / "data",
                    work_dir=root / "work",
                    knowledgebase_dir=root / "kb",
                )
            )
            config.ensure_dirs()
            store = Store(config.db_path)
            try:
                store.init()
                job = store.enqueue_seed(seed_from_manual(minute_token="obcn_git_retry"))
                pipeline = Pipeline(config, store)
                failed = subprocess.CompletedProcess(
                    ["git", "fetch", "origin"],
                    128,
                    "",
                    "Connection reset by peer",
                )
                succeeded = subprocess.CompletedProcess(
                    ["git", "fetch", "origin"],
                    0,
                    "",
                    "",
                )
                with (
                    patch.object(pipeline, "run_git", side_effect=[failed, failed, succeeded]) as run,
                    patch("lark_asr.pipeline.time.sleep") as sleep,
                ):
                    self.assertTrue(
                        pipeline.run_git_or_fail(
                            job,
                            root / "codex",
                            "fetch-before-codex",
                            ["fetch", "origin"],
                        )
                    )
                self.assertEqual(run.call_count, 3)
                self.assertEqual([call.args[1] for call in run.call_args_list], [
                    "fetch-before-codex",
                    "fetch-before-codex-retry-2",
                    "fetch-before-codex-retry-3",
                ])
                self.assertEqual([call.args[0] for call in sleep.call_args_list], [2, 5])
                self.assertEqual(store.get(job.id).status, "queued")
            finally:
                store.close()

    def test_short_empty_recording_completes_without_asr(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fake_cli = root / "fake-lark-cli"
            fake_cli.write_text(
                textwrap.dedent(
                    """\
                    #!/usr/bin/env python3
                    import pathlib
                    import sys

                    args = sys.argv[1:]
                    if args[:2] == ["vc", "+notes"]:
                        output = pathlib.Path(args[args.index("--output-dir") + 1])
                        output.mkdir(parents=True, exist_ok=True)
                        (output / "transcript.txt").write_text("关键词:\\n", encoding="utf-8")
                        print('{"ok": true}')
                        raise SystemExit(0)
                    if args[:2] == ["minutes", "+download"]:
                        output = pathlib.Path(args[args.index("--output") + 1])
                        output.parent.mkdir(parents=True, exist_ok=True)
                        output.write_bytes(b"short audio")
                        print('{"ok": true}')
                        raise SystemExit(0)
                    raise SystemExit(2)
                    """
                ),
                encoding="utf-8",
            )
            os.chmod(fake_cli, 0o755)

            asr_marker = root / "asr-ran"
            config = Config(
                paths=PathsConfig(
                    state_dir=root / "data",
                    work_dir=root / "work",
                    knowledgebase_dir=root / "kb",
                ),
                lark=LarkConfig(cli=str(fake_cli)),
                pipeline=PipelineConfig(
                    minimum_transcript_chars=20,
                    minimum_media_duration_seconds=5.0,
                    resolve_retries=(),
                ),
                asr=AsrConfig(enabled=True, command=f"touch {asr_marker}"),
            )
            config.ensure_dirs()
            store = Store(config.db_path)
            try:
                store.init()
                job = store.enqueue_seed(seed_from_manual(minute_token="obcn_short"))
                with patch("lark_asr.pipeline.media_duration_seconds", return_value=0.88):
                    count = Pipeline(config, store).process_due_once()
                self.assertEqual(count, 1)
                updated = store.get(job.id)
                self.assertIsNotNone(updated)
                assert updated is not None
                self.assertEqual(updated.status, "completed_no_content")
                self.assertEqual(updated.last_error, "")
                self.assertTrue(Path(updated.media_path).exists())
                self.assertFalse(asr_marker.exists())
            finally:
                store.close()

    def test_feishu_transcript_path_completes_without_asr(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fake_cli = root / "fake-lark-cli"
            fake_cli.write_text(
                textwrap.dedent(
                    """\
                    #!/usr/bin/env python3
                    import pathlib
                    import sys

                    args = sys.argv[1:]
                    if args[:2] == ["vc", "+notes"]:
                        output = pathlib.Path(args[args.index("--output-dir") + 1])
                        output.mkdir(parents=True, exist_ok=True)
                        (output / "transcript.md").write_text(
                            "Speaker 1: Demo Project会议转写内容，已经由飞书生成，因此不需要本地 ASR。\\n" * 3,
                            encoding="utf-8",
                        )
                        print('{"ok": true}')
                        raise SystemExit(0)
                    raise SystemExit(2)
                    """
                ),
                encoding="utf-8",
            )
            os.chmod(fake_cli, 0o755)

            config = Config(
                paths=PathsConfig(
                    state_dir=root / "data",
                    work_dir=root / "work",
                    knowledgebase_dir=root / "kb",
                ),
                lark=LarkConfig(cli=str(fake_cli)),
                pipeline=PipelineConfig(minimum_transcript_chars=20),
            )
            config.ensure_dirs()
            store = Store(config.db_path)
            try:
                store.init()
                job = store.enqueue_seed(seed_from_manual(minute_token="obcn_test"))
                count = Pipeline(config, store).process_due_once()
                self.assertEqual(count, 1)
                updated = store.get(job.id)
                self.assertIsNotNone(updated)
                assert updated is not None
                self.assertEqual(updated.status, "completed")
                self.assertTrue(updated.transcript_path.endswith("transcript.md"))
            finally:
                store.close()

    def test_codex_auto_write_uses_full_auto(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fake_cli = root / "fake-lark-cli"
            fake_cli.write_text(
                textwrap.dedent(
                    """\
                    #!/usr/bin/env python3
                    import pathlib
                    import sys

                    args = sys.argv[1:]
                    if args[:2] == ["vc", "+notes"]:
                        output = pathlib.Path(args[args.index("--output-dir") + 1])
                        output.mkdir(parents=True, exist_ok=True)
                        (output / "transcript.md").write_text(
                            "Speaker 1: Demo Project会议转写内容，已经由飞书生成。\\n" * 3,
                            encoding="utf-8",
                        )
                        print('{"ok": true}')
                        raise SystemExit(0)
                    raise SystemExit(2)
                    """
                ),
                encoding="utf-8",
            )
            os.chmod(fake_cli, 0o755)

            fake_codex = root / "fake-codex"
            fake_codex.write_text(
                textwrap.dedent(
                    """\
                    #!/usr/bin/env python3
                    import json
                    import pathlib
                    import sys

                    (pathlib.Path.cwd() / "codex-args.json").write_text(
                        json.dumps(sys.argv[1:], ensure_ascii=False),
                        encoding="utf-8",
                    )
                    (pathlib.Path.cwd() / "codex-output.md").write_text(
                        "Codex 写入知识库内容。\\n",
                        encoding="utf-8",
                    )
                    raise SystemExit(0)
                    """
                ),
                encoding="utf-8",
            )
            os.chmod(fake_codex, 0o755)

            knowledgebase_dir = init_knowledgebase_repo(root)
            config = Config(
                paths=PathsConfig(
                    state_dir=root / "data",
                    work_dir=root / "work",
                    knowledgebase_dir=knowledgebase_dir,
                ),
                lark=LarkConfig(cli=str(fake_cli)),
                pipeline=PipelineConfig(minimum_transcript_chars=20, auto_kb_write=True),
                codex=CodexConfig(enabled=True, cmd=str(fake_codex), reasoning_effort=""),
            )
            config.ensure_dirs()
            store = Store(config.db_path)
            try:
                store.init()
                job = store.enqueue_seed(seed_from_manual(minute_token="obcn_test"))
                count = Pipeline(config, store).process_due_once()
                self.assertEqual(count, 1)
                updated = store.get(job.id)
                self.assertIsNotNone(updated)
                assert updated is not None
                self.assertEqual(updated.status, "completed")

                command = (knowledgebase_dir / "codex-args.json").read_text(encoding="utf-8")
                self.assertIn("--dangerously-bypass-approvals-and-sandbox", command)
                self.assertNotIn("--full-auto", command)
                self.assertIn("--skip-git-repo-check", command)
                self.assertNotIn('"-a"', command)
                self.assertNotIn("--sandbox", command)
                self.assertEqual(git(["status", "--porcelain"], knowledgebase_dir).stdout.strip(), "")
                self.assertIn(
                    "docs(asr): import meeting transcript",
                    git(["log", "--oneline", "origin/main", "-1"], knowledgebase_dir).stdout,
                )
                git_commands = [
                    json.loads(path.read_text(encoding="utf-8"))
                    for path in (
                        root / "work" / "minute_obcn_test" / "codex" / "git"
                    ).glob("*.command.json")
                ]
                self.assertIn(["git", "fetch", "origin"], git_commands)
                self.assertIn(["git", "rebase", "origin/main"], git_commands)
                self.assertFalse(
                    any(command[:3] == ["git", "pull", "--rebase"] for command in git_commands)
                )
            finally:
                store.close()

    def test_codex_auto_write_rebases_and_pushes_when_remote_moves(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fake_cli = root / "fake-lark-cli"
            fake_cli.write_text(
                textwrap.dedent(
                    """\
                    #!/usr/bin/env python3
                    import pathlib
                    import sys

                    args = sys.argv[1:]
                    if args[:2] == ["vc", "+notes"]:
                        output = pathlib.Path(args[args.index("--output-dir") + 1])
                        output.mkdir(parents=True, exist_ok=True)
                        (output / "transcript.md").write_text(
                            "Speaker 1: Demo Project会议转写内容，已经由飞书生成。\\n" * 3,
                            encoding="utf-8",
                        )
                        print('{"ok": true}')
                        raise SystemExit(0)
                    raise SystemExit(2)
                    """
                ),
                encoding="utf-8",
            )
            os.chmod(fake_cli, 0o755)

            knowledgebase_dir = init_knowledgebase_repo(root)
            remote_clone = root / "remote-clone"
            git(["clone", "-b", "main", str(root / "origin.git"), str(remote_clone)], root)
            configure_git_user(remote_clone)

            fake_codex = root / "fake-codex"
            fake_codex.write_text(
                textwrap.dedent(
                    """\
                    #!/usr/bin/env python3
                    import os
                    import pathlib
                    import subprocess

                    remote = pathlib.Path(os.environ["REMOTE_CLONE"])
                    (remote / "remote.md").write_text("remote moved while Codex ran\\n", encoding="utf-8")
                    subprocess.run(["git", "add", "remote.md"], cwd=remote, check=True)
                    subprocess.run(["git", "commit", "-m", "docs: remote move"], cwd=remote, check=True)
                    subprocess.run(["git", "push", "origin", "main"], cwd=remote, check=True)

                    (pathlib.Path.cwd() / "local.md").write_text("local Codex change\\n", encoding="utf-8")
                    raise SystemExit(0)
                    """
                ),
                encoding="utf-8",
            )
            os.chmod(fake_codex, 0o755)

            config = Config(
                paths=PathsConfig(
                    state_dir=root / "data",
                    work_dir=root / "work",
                    knowledgebase_dir=knowledgebase_dir,
                ),
                lark=LarkConfig(cli=str(fake_cli), env={"REMOTE_CLONE": str(remote_clone)}),
                pipeline=PipelineConfig(minimum_transcript_chars=20, auto_kb_write=True),
                codex=CodexConfig(enabled=True, cmd=str(fake_codex), reasoning_effort=""),
            )
            config.ensure_dirs()
            store = Store(config.db_path)
            try:
                store.init()
                job = store.enqueue_seed(seed_from_manual(minute_token="obcn_remote_move"))
                count = Pipeline(config, store).process_due_once()
                self.assertEqual(count, 1)
                updated = store.get(job.id)
                self.assertIsNotNone(updated)
                assert updated is not None
                self.assertEqual(updated.status, "completed")
                self.assertEqual(git(["status", "--porcelain"], knowledgebase_dir).stdout.strip(), "")

                remote_log = git(["log", "--oneline", "origin/main", "-3"], knowledgebase_dir).stdout
                self.assertIn("docs(asr): import meeting transcript", remote_log)
                self.assertIn("docs: remote move", remote_log)
            finally:
                store.close()

    def test_partial_feishu_transcript_falls_back_to_local_asr(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fake_cli = root / "fake-lark-cli"
            fake_cli.write_text(
                textwrap.dedent(
                    """\
                    #!/usr/bin/env python3
                    import pathlib
                    import sys

                    args = sys.argv[1:]
                    if args[:2] == ["vc", "+notes"]:
                        output = pathlib.Path(args[args.index("--output-dir") + 1])
                        output.mkdir(parents=True, exist_ok=True)
                        (output / "transcript.txt").write_text(
                            "2026-05-14 20:03:03 CST|16分钟 14秒\\n\\n"
                            "Bob 00:00:00.160\\n开场。\\n\\n"
                            "RX 00:04:59.990\\n飞书只给到了前五分钟。\\n",
                            encoding="utf-8",
                        )
                        print('{"ok": true}')
                        raise SystemExit(0)
                    if args[:2] == ["minutes", "+download"]:
                        output = pathlib.Path(args[args.index("--output") + 1])
                        output.parent.mkdir(parents=True, exist_ok=True)
                        output.write_bytes(b"fake audio")
                        print('{"ok": true}')
                        raise SystemExit(0)
                    raise SystemExit(2)
                    """
                ),
                encoding="utf-8",
            )
            os.chmod(fake_cli, 0o755)

            fake_asr = root / "fake-asr.sh"
            fake_asr.write_text(
                textwrap.dedent(
                    """\
                    #!/usr/bin/env bash
                    set -euo pipefail
                    out_dir=""
                    while [ "$#" -gt 0 ]; do
                      case "$1" in
                        --output-dir) out_dir="$2"; shift 2 ;;
                        *) shift ;;
                      esac
                    done
                    mkdir -p "$out_dir"
                    mkdir -p "$out_dir/funasr"
                    printf 'FunASR 中间稿更长但不是最终稿。%.0s\\n' {1..20} > "$out_dir/funasr/raw.md"
                    printf '本地 ASR 最终转写，覆盖完整会议内容，因此应该进入知识库处理。\\n' > "$out_dir/transcript.md"
                    echo "$out_dir/transcript.md"
                    """
                ),
                encoding="utf-8",
            )
            os.chmod(fake_asr, 0o755)

            config = Config(
                paths=PathsConfig(
                    state_dir=root / "data",
                    work_dir=root / "work",
                    knowledgebase_dir=root / "kb",
                ),
                lark=LarkConfig(cli=str(fake_cli)),
                pipeline=PipelineConfig(minimum_transcript_chars=20),
                asr=AsrConfig(
                    enabled=True,
                    command=f"{fake_asr} --input {{media_path}} --output-dir {{job_dir}}/local_asr",
                    output_glob="local_asr/**/*.md",
                ),
            )
            config.ensure_dirs()
            store = Store(config.db_path)
            try:
                store.init()
                job = store.enqueue_seed(seed_from_manual(minute_token="obcn_partial"))
                count = Pipeline(config, store).process_due_once()
                self.assertEqual(count, 1)
                updated = store.get(job.id)
                self.assertIsNotNone(updated)
                assert updated is not None
                self.assertEqual(updated.status, "completed")
                self.assertIn("local_asr", updated.transcript_path)
                self.assertTrue(updated.transcript_path.endswith("local_asr/transcript.md"))
                self.assertTrue(Path(updated.media_path).exists())
            finally:
                store.close()

    def test_force_local_asr_skips_feishu_transcript(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fake_cli = root / "fake-lark-cli"
            fake_cli.write_text(
                textwrap.dedent(
                    """\
                    #!/usr/bin/env python3
                    import pathlib
                    import sys

                    args = sys.argv[1:]
                    if args[:2] == ["vc", "+notes"]:
                        raise SystemExit(42)
                    if args[:2] == ["minutes", "+download"]:
                        output = pathlib.Path(args[args.index("--output") + 1])
                        output.parent.mkdir(parents=True, exist_ok=True)
                        output.write_bytes(b"fake audio")
                        print('{"ok": true}')
                        raise SystemExit(0)
                    raise SystemExit(2)
                    """
                ),
                encoding="utf-8",
            )
            os.chmod(fake_cli, 0o755)

            fake_asr = root / "fake-asr.sh"
            fake_asr.write_text(
                textwrap.dedent(
                    """\
                    #!/usr/bin/env bash
                    set -euo pipefail
                    input=""
                    out_dir=""
                    while [ "$#" -gt 0 ]; do
                      case "$1" in
                        --input) input="$2"; shift 2 ;;
                        --output-dir) out_dir="$2"; shift 2 ;;
                        *) shift ;;
                      esac
                    done
                    test -f "$input"
                    mkdir -p "$out_dir"
                    printf '强制本地 ASR 转写，跳过飞书文本结果，直接使用本地音频。\\n' > "$out_dir/transcript.md"
                    """
                ),
                encoding="utf-8",
            )
            os.chmod(fake_asr, 0o755)

            config = Config(
                paths=PathsConfig(
                    state_dir=root / "data",
                    work_dir=root / "work",
                    knowledgebase_dir=root / "kb",
                ),
                lark=LarkConfig(cli=str(fake_cli)),
                pipeline=PipelineConfig(minimum_transcript_chars=20, force_local_asr=True),
                asr=AsrConfig(
                    enabled=True,
                    command=f"{fake_asr} --input {{media_path}} --output-dir {{job_dir}}/local_asr",
                    output_glob="local_asr/**/*.md",
                ),
            )
            config.ensure_dirs()
            media_path = root / "media with spaces" / "recording intro.m4a"
            media_path.parent.mkdir(parents=True)
            media_path.write_bytes(b"fake audio")
            store = Store(config.db_path)
            try:
                store.init()
                job = store.enqueue_seed(
                    seed_from_manual(minute_token="obcn_force", media_path=str(media_path))
                )
                count = Pipeline(config, store).process_due_once()
                self.assertEqual(count, 1)
                updated = store.get(job.id)
                self.assertIsNotNone(updated)
                assert updated is not None
                self.assertEqual(updated.status, "completed")
                self.assertIn("local_asr", updated.transcript_path)
                self.assertFalse((root / "work" / job.id / "feishu_notes").exists())
            finally:
                store.close()


if __name__ == "__main__":
    unittest.main()
