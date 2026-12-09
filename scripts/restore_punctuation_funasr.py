#!/usr/bin/env python3
import argparse
import json
import re
import time
import unicodedata
from pathlib import Path
from typing import Iterable

def stamp(ms: int | float) -> str:
    total_ms = int(round(float(ms)))
    hours, rem = divmod(total_ms, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    seconds, millis = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}.{millis:03d}"


def normalize_text(text: str) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    if not re.search(r"[\u4e00-\u9fff]", text):
        return text
    text = text.replace(",", "，").replace("?", "？").replace("!", "！")
    text = re.sub(r"\s*([，。！？；：])\s*", r"\1", text)
    text = re.sub(r"(?<=[\u4e00-\u9fff])\s+(?=[\u4e00-\u9fff])", "", text)
    text = re.sub(r"([，。！？；：])\1+", r"\1", text)
    return text


def chunks(text: str, max_chars: int) -> Iterable[str]:
    text = normalize_text(text)
    while len(text) > max_chars:
        cut = max(text.rfind(mark, 0, max_chars) for mark in "，。！？；： ")
        if cut < max_chars // 2:
            cut = max_chars
        yield text[:cut].strip()
        text = text[cut:].strip()
    if text:
        yield text


def batched(items: list[str], size: int) -> Iterable[list[str]]:
    for idx in range(0, len(items), size):
        yield items[idx : idx + size]


def text_content(text: str) -> str:
    return "".join(c for c in text if not c.isspace() and not unicodedata.category(c).startswith("P"))


def punctuation_only(source: str, target: str) -> str:
    """Use model punctuation while preserving source words and their spacing."""
    if text_content(source) != text_content(target):
        print(
            "warning: punctuation model changed transcript content; keeping source text",
            flush=True,
        )
        return source

    def split(text):
        letters, gaps = [], [""]
        for char in text:
            if char.isspace() or unicodedata.category(char).startswith("P"):
                gaps[-1] += char
            else:
                letters.append(char)
                gaps.append("")
        return letters, gaps

    letters, original_gaps = split(source)
    _, target_gaps = split(target)
    result = []
    for index, gap in enumerate(original_gaps):
        inside_word = (
            0 < index < len(letters) and not gap
            and letters[index - 1].isascii() and letters[index - 1].isalnum()
            and letters[index].isascii() and letters[index].isalnum()
        )
        if inside_word or any(unicodedata.category(c).startswith("P") for c in gap):
            result.append(gap)
        else:
            punctuation = "".join(c for c in target_gaps[index] if not c.isspace())
            result.append(punctuation + gap)
        if index < len(letters):
            result.append(letters[index])
    return "".join(result)


def restore_segments(model, segments: list[dict], max_chars: int, batch_size: int) -> list[dict]:
    chunk_texts: list[str] = []
    chunk_refs: list[int] = []
    restored_parts: list[list[str]] = [[] for _ in segments]

    for idx, seg in enumerate(segments):
        if not re.search(r"[\u4e00-\u9fff]", seg.get("text", "")):
            restored_parts[idx].append(seg.get("text", ""))
            continue
        parts = list(chunks(seg.get("text", ""), max_chars))
        if not parts:
            restored_parts[idx].append(seg.get("text", ""))
            continue
        for part in parts:
            chunk_texts.append(part)
            chunk_refs.append(idx)

    done = 0
    for batch in batched(chunk_texts, batch_size):
        result = model.generate(input=batch, cache={})
        if not isinstance(result, list) or len(result) != len(batch):
            raise ValueError("punctuation model returned an incomplete batch")
        for source, item in zip(batch, result):
            target = str(item.get("text", ""))
            target = punctuation_only(source, target)
            target_idx = chunk_refs[done]
            restored_parts[target_idx].append(target)
            done += 1
        print(f"punctuated {done}/{len(chunk_texts)} chunks", flush=True)

    for idx, seg in enumerate(segments):
        restored = normalize_text(" ".join(restored_parts[idx]))
        if text_content(seg["text"]) != text_content(restored):
            raise ValueError("punctuation restoration lost transcript content")
        seg["text"] = restored
    return segments


def write_txt(path: Path, segments: list[dict]) -> None:
    lines = [
        f"[{stamp(seg['start_ms'])} - {stamp(seg['end_ms'])}] {seg['speaker']}: {seg['text']}"
        for seg in segments
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_md(path: Path, segments: list[dict], metadata: dict) -> None:
    lines = [
        "# Whisper large-v3 Transcript With Speakers And Punctuation",
        "",
        f"- Source: `{metadata.get('source')}`",
        f"- Punctuation model: `{metadata.get('punctuation_model')}`",
        f"- Punctuation elapsed: `{metadata.get('punctuation_elapsed_seconds')}` seconds",
    ]
    asr_metadata = metadata.get("asr_metadata") or {}
    gap_fallback = asr_metadata.get("gap_fallback") or []
    if gap_fallback:
        lines.extend([
            "",
            f"> 注：本稿主体为 Whisper。其中 {len(gap_fallback)} 段低音量发言由 FunASR 文本补全，"
            f"共 {asr_metadata.get('gap_fallback_seconds', '未记录')} 秒；"
            "补全区间与来源见 JSON metadata.gap_fallback。",
        ])
    lines.extend([
        "",
        "| Time | Speaker | Text |",
        "|---|---|---|",
    ])
    for seg in segments:
        text = seg["text"].replace("|", "\\|")
        lines.append(f"| {stamp(seg['start_ms'])} - {stamp(seg['end_ms'])} | {seg['speaker']} | {text} |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-json", required=True)
    parser.add_argument("--out-prefix", required=True)
    parser.add_argument("--model", default="ct-punc")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--max-chars", type=int, default=260)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    input_path = Path(args.input_json)
    out_prefix = Path(args.out_prefix)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)

    data = json.loads(input_path.read_text(encoding="utf-8"))
    segments = [dict(seg) for seg in data["segments"]]

    started = time.time()
    model = None
    if any(re.search(r"[\u4e00-\u9fff]", seg.get("text", "")) for seg in segments):
        from funasr import AutoModel

        model = AutoModel(
            model=args.model,
            device=args.device,
            disable_update=True,
            disable_pbar=True,
        )
    segments = restore_segments(model, segments, args.max_chars, args.batch_size)

    metadata = dict(data.get("metadata", {}))
    metadata.update(
        {
            "source": str(input_path),
            "punctuation_model": args.model,
            "punctuation_elapsed_seconds": round(time.time() - started, 3),
        }
    )
    output = {"metadata": metadata, "segments": segments}
    json_path = Path(f"{out_prefix}.json")
    json_path.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    write_txt(Path(f"{out_prefix}.txt"), segments)
    write_md(Path(f"{out_prefix}.md"), segments, metadata)
    print(json_path)


if __name__ == "__main__":
    main()
