import os
from pathlib import Path
import subprocess
import tempfile
import unittest


WRAPPER = Path(__file__).parents[1] / "scripts" / "asr_fallback.sh"


class AsrWrapperTests(unittest.TestCase):
    def test_required_stage_failures_do_not_publish_a_fallback_transcript(self):
        for stage in ("transcribe_faster_whisper.py", "label_whisper_with_speakers.py",
                      "restore_punctuation_funasr.py"):
            with self.subTest(stage=stage), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                runner = root / "fake-python"
                runner.write_text("""#!/usr/bin/env python3
import os, pathlib, sys
args = sys.argv[1:]
stage = pathlib.Path(args[0]).name
if stage == os.environ["FAIL_STAGE"]:
    sys.exit(9)
def arg(name):
    return args[args.index(name) + 1]
if stage == "transcribe_funasr.py":
    prefix = pathlib.Path(arg("--out-dir")) / "audio.funasr"
elif stage == "transcribe_faster_whisper.py":
    prefix = pathlib.Path(arg("--out-dir")) / "audio.large-v3"
else:
    prefix = pathlib.Path(arg("--out-prefix"))
prefix.parent.mkdir(parents=True, exist_ok=True)
for suffix in (".json", ".md", ".txt"):
    pathlib.Path(str(prefix) + suffix).write_text("intermediate transcript")
""")
                runner.chmod(0o755)
                output = root / "output"
                result = subprocess.run(
                    ["bash", str(WRAPPER), "--input", str(root / "audio.wav"),
                     "--output-dir", str(output)],
                    env={**os.environ, "LARK_ASR_PYTHON": str(runner), "FAIL_STAGE": stage,
                         "LARK_ASR_USE_WHISPER": "1", "LARK_ASR_RESTORE_PUNCTUATION": "1",
                         "LARK_ASR_SPEAKER_PROFILE": ""},
                    text=True, capture_output=True,
                )
                self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertFalse((output / "transcript.md").exists())
