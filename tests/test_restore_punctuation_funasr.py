import importlib.util
from pathlib import Path
import unittest
from unittest.mock import Mock


spec = importlib.util.spec_from_file_location(
    "restore_punctuation", Path(__file__).parents[1] / "scripts" / "restore_punctuation_funasr.py"
)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class PunctuationTests(unittest.TestCase):
    def test_english_is_preserved_without_model_call(self):
        model = Mock()
        text = "Hello, world! Revenue was $12.50; are you ready?"
        result = module.restore_segments(model, [{"text": text}], 260, 32)
        self.assertEqual(result[0]["text"], text)
        model.generate.assert_not_called()

    def test_missing_outputs_fail_instead_of_shifting_or_deleting_text(self):
        model = Mock()
        model.generate.return_value = [{"text": "甲。"}]
        with self.assertRaisesRegex(ValueError, "incomplete batch"):
            module.restore_segments(model, [{"text": "甲"}, {"text": "乙"}], 260, 32)

    def test_changed_words_keep_source_text(self):
        model = Mock()
        model.generate.return_value = [{"text": "同意签约。"}]
        result = module.restore_segments(model, [{"text": "不同意签约"}], 260, 32)
        self.assertEqual(result[0]["text"], "不同意签约")

    def test_valid_punctuation_preserves_content(self):
        model = Mock()
        model.generate.side_effect = lambda input, **kwargs: [{"text": s + "。"} for s in input]
        result = module.restore_segments(model, [{"text": "我们使用 Alpha 项目"}], 260, 32)
        self.assertEqual(result[0]["text"], "我们使用 Alpha 项目。")

    def test_changed_numbers_keep_source_instead_of_model_value(self):
        self.assertEqual(
            module.punctuation_only("使用Agent，价格12.50美元", "使用A gent，。价格1250美元。"),
            "使用Agent，价格12.50美元。",
        )

    def test_model_spacing_preserves_english_terms_and_decimal_values(self):
        self.assertEqual(
            module.normalize_text(module.punctuation_only(
                "使用Agent 价格12.50美元", "使用Agent，价格12.50美元。"
            )),
            "使用Agent，价格12.50美元。",
        )
