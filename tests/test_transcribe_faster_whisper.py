import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch


def load_script():
    script = Path(__file__).resolve().parents[1] / "scripts" / "transcribe_faster_whisper.py"
    spec = importlib.util.spec_from_file_location("transcribe_faster_whisper", script)
    assert spec is not None
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


class TranscribeFasterWhisperTest(unittest.TestCase):
    def test_coverage_detects_missing_opening_but_ignores_silence(self):
        module = load_script()
        reference = [{"start_ms": 0, "end_ms": 30000, "text": "speech"}]
        late = [SimpleNamespace(start=20, end=30, text="ending")]
        self.assertTrue(module.speech_coverage(late, reference)["large_gaps"])
        reference[0]["start_ms"] = 20000
        self.assertEqual(module.speech_coverage(late, reference)["large_gaps"], [])
        reference.append(dict(reference[0]))
        self.assertEqual(module.speech_coverage(late, reference)["reference_speech_seconds"], 10)

    def test_incomplete_hinted_decode_retries_same_model_and_records_accepted_settings(self):
        module = load_script()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "terms.md").write_text("## 已确认热词\n| Alpha | Alias |\n")
            (root / "context.txt").write_text("Alias")
            (root / "reference.json").write_text(json.dumps({
                "segments": [{"start_ms": 0, "end_ms": 30000, "text": "speech"}],
            }))
            def segment(start):
                return SimpleNamespace(id=0, start=start, end=30, text="Alias", words=[],
                                       avg_logprob=-0.1, compression_ratio=1, no_speech_prob=0)
            model = MagicMock()
            model.hf_tokenizer.encode.return_value = SimpleNamespace(ids=[1])
            model.transcribe.side_effect = [
                (iter([segment(20)]), SimpleNamespace(duration=30)),
                (iter([segment(0)]), SimpleNamespace(duration=30)),
            ]
            whisper = SimpleNamespace(WhisperModel=MagicMock(return_value=model))
            argv = ["transcribe", str(root / "audio.wav"), "--out-dir", str(root),
                    "--terminology-file", str(root / "terms.md"),
                    "--terminology-context", str(root / "context.txt"),
                    "--speech-reference-json", str(root / "reference.json")]
            with patch.dict(sys.modules, {"faster_whisper": whisper}), patch.object(sys, "argv", argv):
                module.main()
            self.assertEqual([c.kwargs["hotwords"] for c in model.transcribe.call_args_list], ["Alpha", None])
            metadata = json.loads((root / "audio.large-v3.json").read_text())["metadata"]
            self.assertIsNone(metadata["decode_hotwords"])
            self.assertEqual(metadata["decode_hotwords_attempted"], "Alpha")
            self.assertTrue(metadata["decode_hotwords_retry_reason"])
            self.assertEqual(metadata["speech_coverage"]["large_gaps"], [])

    def test_persistent_gaps_are_repaired_in_bounded_windows(self):
        module = load_script()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "terms.md").write_text("## 已确认热词\n| Alpha | Alias |\n")
            (root / "context.txt").write_text("Alias")
            (root / "reference.json").write_text(json.dumps({
                "segments": [{"start_ms": 0, "end_ms": 30000, "text": "补转内容"}],
            }))
            def segment(start, end, text):
                return SimpleNamespace(id=0, start=start, end=end, text=text, words=[],
                                       avg_logprob=-0.1, compression_ratio=1, no_speech_prob=0)
            model = MagicMock()
            model.hf_tokenizer.encode.return_value = SimpleNamespace(ids=[1])
            model.transcribe.side_effect = [
                (iter([segment(0, 12, "Alias")]), SimpleNamespace(duration=30)),
                (iter([segment(0, 12, "Alias")]), SimpleNamespace(duration=30)),
                (iter([segment(12, 30, "补转")]), SimpleNamespace(duration=30)),
            ]
            whisper = SimpleNamespace(WhisperModel=MagicMock(return_value=model))
            argv = ["transcribe", str(root / "audio.wav"), "--out-dir", str(root),
                    "--terminology-file", str(root / "terms.md"),
                    "--terminology-context", str(root / "context.txt"),
                    "--speech-reference-json", str(root / "reference.json")]
            with patch.dict(sys.modules, {"faster_whisper": whisper}), patch.object(sys, "argv", argv):
                module.main()
            repair = model.transcribe.call_args_list[-1].kwargs
            self.assertTrue(repair["clip_timestamps"].startswith("12.2"))
            self.assertIsNone(repair["no_speech_threshold"])
            result = json.loads((root / "audio.large-v3.json").read_text())
            self.assertEqual(result["metadata"]["speech_coverage"]["large_gaps"], [])
            self.assertEqual(len(result["metadata"]["gap_repair"]), 1)
            self.assertEqual([item["id"] for item in result["segments"]], [0, 1])

    def test_gap_fallback_fills_low_volume_gaps_with_funasr(self):
        module = load_script()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "terms.md").write_text("## 已确认热词\n| Alpha | Alias |\n")
            (root / "context.txt").write_text("Alias")
            (root / "reference.json").write_text(json.dumps({
                "segments": [{"start_ms": 0, "end_ms": 30000, "text": "补转内容"}],
            }))
            def segment(start, end, text):
                return SimpleNamespace(id=0, start=start, end=end, text=text, words=[],
                                       avg_logprob=-0.1, compression_ratio=1, no_speech_prob=0)
            model = MagicMock()
            model.hf_tokenizer.encode.return_value = SimpleNamespace(ids=[1])
            model.transcribe.side_effect = [
                (iter([segment(0, 12, "Alias")]), SimpleNamespace(duration=30)),
                (iter([segment(0, 12, "Alias")]), SimpleNamespace(duration=30)),
                (iter([segment(12, 30, "然后然后然后然后")]), SimpleNamespace(duration=30)),
            ]
            whisper = SimpleNamespace(WhisperModel=MagicMock(return_value=model))
            argv = ["transcribe", str(root / "audio.wav"), "--out-dir", str(root),
                    "--terminology-file", str(root / "terms.md"),
                    "--terminology-context", str(root / "context.txt"),
                    "--speech-reference-json", str(root / "reference.json"),
                    "--allow-gap-fallback", "--gap-fallback-max-fraction", "0.7"]
            with patch.dict(sys.modules, {"faster_whisper": whisper}), patch.object(sys, "argv", argv):
                module.main()
            result = json.loads((root / "audio.large-v3.json").read_text())
            self.assertEqual(result["metadata"]["speech_coverage"]["large_gaps"], [])
            self.assertEqual(len(result["metadata"]["gap_fallback"]), 1)
            self.assertEqual(result["metadata"]["gap_fallback"][0]["source"], "funasr")
            self.assertEqual(result["segments"][-1]["text"], "补转内容")
            self.assertEqual(result["segments"][-1]["source"], "funasr_gap_fill")

    def test_gap_fallback_over_limit_fails(self):
        module = load_script()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "terms.md").write_text("## 已确认热词\n| Alpha | Alias |\n")
            (root / "context.txt").write_text("Alias")
            (root / "reference.json").write_text(json.dumps({
                "segments": [{"start_ms": 0, "end_ms": 30000, "text": "补转内容"}],
            }))
            def segment(start, end, text):
                return SimpleNamespace(id=0, start=start, end=end, text=text, words=[],
                                       avg_logprob=-0.1, compression_ratio=1, no_speech_prob=0)
            model = MagicMock()
            model.hf_tokenizer.encode.return_value = SimpleNamespace(ids=[1])
            model.transcribe.side_effect = [
                (iter([segment(0, 12, "Alias")]), SimpleNamespace(duration=30)),
                (iter([segment(0, 12, "Alias")]), SimpleNamespace(duration=30)),
                (iter([segment(12, 30, "然后然后然后然后")]), SimpleNamespace(duration=30)),
            ]
            whisper = SimpleNamespace(WhisperModel=MagicMock(return_value=model))
            argv = ["transcribe", str(root / "audio.wav"), "--out-dir", str(root),
                    "--terminology-file", str(root / "terms.md"),
                    "--terminology-context", str(root / "context.txt"),
                    "--speech-reference-json", str(root / "reference.json"),
                    "--allow-gap-fallback", "--gap-fallback-max-fraction", "0.1"]
            with patch.dict(sys.modules, {"faster_whisper": whisper}), patch.object(sys, "argv", argv):
                with self.assertRaisesRegex(RuntimeError, "exceeds"):
                    module.main()

    def test_suspicious_text_rejects_repetition_and_known_hallucinations(self):
        module = load_script()
        self.assertTrue(module.suspicious_text("然后然后然后然后"))
        self.assertTrue(module.suspicious_text("谢谢大家"))
        self.assertFalse(module.suspicious_text("补转内容"))

    def test_large_glossary_is_loaded_while_decoder_budget_is_separate(self):
        module = load_script()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "terms.md"
            path.write_text("## 已确认热词\n" + "".join(
                f"| Product{i} | ProductAlias{i} |\n" for i in range(1000)
            ), encoding="utf-8")
            self.assertEqual(len(module.load_confirmed_terminology(path)), 1000)

    def test_decode_hotwords_budget_preserves_complete_standard_names(self):
        module = load_script()
        tokenizer = MagicMock()
        tokenizer.encode.side_effect = lambda text, **kwargs: SimpleNamespace(ids=list(text))
        terms = [
            {"standard": "Alpha", "aliases": ["Alias"]},
            {"standard": "too long for this budget", "aliases": []},
            {"standard": "DSPy", "aliases": []},
        ]
        with patch.object(module, "MAX_HOTWORD_TOKENS", 12):
            hotwords, omitted = module.build_decode_hotwords(terms, tokenizer, "Alias DSPy too long for this budget")
        self.assertEqual(hotwords, "Alpha, DSPy")
        self.assertEqual(omitted, ["too long for this budget"])
        self.assertEqual(module.build_decode_hotwords([], tokenizer, ""), (None, []))
        self.assertEqual(module.build_decode_hotwords(terms, tokenizer, ""), (None, []))
        self.assertEqual(module.build_decode_hotwords(terms, tokenizer, "Aliass"), (None, []))
        self.assertEqual(module.build_decode_hotwords(terms, tokenizer, "Alias"), ("Alpha", []))

    def test_main_passes_hotwords_to_decoder_and_keeps_normalization(self):
        module = load_script()
        for use_terms in (True, False):
            with self.subTest(use_terms=use_terms), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                terms = root / "terms.md"
                terms.write_text("## 已确认热词\n| Alpha | Alias |\n## 候选热词\n| Guess | wrong |\n", encoding="utf-8")
                model = MagicMock()
                model.hf_tokenizer.encode.return_value = SimpleNamespace(ids=[1, 2])
                segment = SimpleNamespace(id=0, start=0, end=1, text="Alias", words=[],
                                          avg_logprob=-0.1, compression_ratio=1, no_speech_prob=0)
                model.transcribe.return_value = (iter([segment]), SimpleNamespace(duration=1))
                whisper = SimpleNamespace(WhisperModel=MagicMock(return_value=model))
                argv = ["transcribe", str(root / "audio.wav"), "--out-dir", str(root)]
                if use_terms:
                    context = root / "context.txt"
                    context.write_text("Alias", encoding="utf-8")
                    argv += ["--terminology-file", str(terms), "--terminology-context", str(context)]
                with patch.dict(sys.modules, {"faster_whisper": whisper}), patch.object(sys, "argv", argv):
                    module.main()
                self.assertEqual(model.transcribe.call_args.kwargs["hotwords"], "Alpha" if use_terms else None)
                result = json.loads((root / "audio.large-v3.json").read_text())
                self.assertEqual(result["metadata"]["decode_hotwords"], "Alpha" if use_terms else None)
                self.assertEqual(result["metadata"]["decode_hotwords_omitted"], [])
                self.assertEqual(result["segments"][0]["text"], "Alpha" if use_terms else "Alias")

    def test_loads_only_confirmed_terminology_and_deduplicates(self):
        module = load_script()
        content = """# ASR热词库

## 已确认热词

| 标准写法 | 常见误识别 | 适用范围 | 依据 |
|---|---|---|---|
| Alpha | Alias | 全局 | 用户确认 |
| `ExamplePlatform` | example.org | 全局 | 项目资料 |
| alpha |  | 全局 | 重复项 |

## 候选热词

| 候选写法 | ASR 原文 | 来源会议 | 待确认事项 |
|---|---|---|---|
| ExampleTool | Art Example | 某会议 | 标准写法待确认 |
"""
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "hotwords.md"
            path.write_text(content, encoding="utf-8")
            terms = module.load_confirmed_terminology(path)

        self.assertEqual(
            terms,
            [
                {"standard": "Alpha", "aliases": ["Alias"]},
                {"standard": "ExamplePlatform", "aliases": ["example.org"]},
            ],
        )
        self.assertNotIn("ExampleTool", [term["standard"] for term in terms])

    def test_requires_confirmed_hotwords_section(self):
        module = load_script()
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "hotwords.md"
            path.write_text("# ASR热词库\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "已确认热词"):
                module.load_confirmed_terminology(path)

    def test_normalizes_confirmed_aliases_without_partial_word_matches(self):
        module = load_script()
        terms = [
            {"standard": "Alpha", "aliases": ["Alias", "示例别名"]},
            {"standard": "Claude Code", "aliases": ["Cloud Code"]},
        ]

        text, corrections = module.normalize_terminology(
            "Alias 和示例别名使用 cloud code，但 cloud codes 是另一段文本。", terms
        )

        self.assertEqual(
            text,
            "Alpha 和Alpha使用 Claude Code，但 cloud codes 是另一段文本。",
        )
        self.assertEqual(corrections, {"Alpha": 2, "Claude Code": 1})

    def test_rejects_aliases_that_map_to_multiple_terms(self):
        module = load_script()
        content = """# ASR热词库

## 已确认热词

| 标准写法 | 常见误识别 | 适用范围 | 依据 |
|---|---|---|---|
| ExamplePlatform | example.org | 全局 | 产品名 |
| example-platform.example | example.org | 全局 | 域名 |
"""
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "hotwords.md"
            path.write_text(content, encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "maps to both"):
                module.load_confirmed_terminology(path)

if __name__ == "__main__":
    unittest.main()
