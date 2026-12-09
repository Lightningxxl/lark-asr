#!/usr/bin/env python3
import argparse
from collections import defaultdict
import json
import re
from pathlib import Path


def stamp(seconds: float, sep: str = ".") -> str:
    millis = int(round(seconds * 1000))
    hours, rem = divmod(millis, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}{sep}{ms:03d}"


def norm_text(text: str) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"(?<=[\u4e00-\u9fff])\s+(?=[\u4e00-\u9fff])", "", text)
    text = re.sub(r"\s+([,.;:!?，。！？；：])", r"\1", text)
    return text


def best_speaker(start_ms: int, end_ms: int, speaker_segments: list[dict]) -> str:
    if end_ms <= start_ms:
        return "UNKNOWN"
    intervals: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for seg in speaker_segments:
        left = max(start_ms, int(seg["start_ms"]))
        right = min(end_ms, int(seg["end_ms"]))
        if right > left:
            intervals[seg.get("speaker") or "UNKNOWN"].append((left, right))
    scores = {}
    for name, ranges in intervals.items():
        covered, previous_end = 0, start_ms
        for left, right in sorted(ranges):
            covered += max(0, right - max(left, previous_end))
            previous_end = max(previous_end, right)
        scores[name] = covered
    ranked = sorted(scores, key=scores.get, reverse=True)
    if not ranked:
        return "UNKNOWN"
    duration = end_ms - start_ms
    if scores[ranked[0]] < 0.6 * duration:
        return "UNKNOWN"
    if len(ranked) > 1 and scores[ranked[1]] >= 0.35 * duration:
        return "UNKNOWN"
    return ranked[0]


def merge_segments(
    segments: list[dict],
    max_gap_ms: int,
    max_segment_ms: int,
    max_segment_chars: int,
) -> list[dict]:
    merged: list[dict] = []
    for seg in segments:
        previous = merged[-1] if merged else None
        combined_text = norm_text(f"{previous['text']} {seg['text']}") if previous else ""
        if (
            previous
            and previous["speaker"] == seg["speaker"]
            and seg["start_ms"] - previous["end_ms"] <= max_gap_ms
            and seg["end_ms"] - previous["start_ms"] <= max_segment_ms
            and len(combined_text) <= max_segment_chars
        ):
            previous["end_ms"] = max(previous["end_ms"], seg["end_ms"])
            previous["text"] = combined_text
            if previous.get("source") != seg.get("source"):
                previous["source"] = "mixed"
        else:
            merged.append(dict(seg))

    for idx, seg in enumerate(merged):
        seg["id"] = idx
    return merged


def label_segments(
    whisper: dict,
    diarization: dict,
    max_gap_ms: int,
    max_segment_ms: int,
    max_segment_chars: int,
) -> list[dict]:
    speaker_segments = sorted(diarization.get("segments", []), key=lambda item: item["start_ms"])
    labeled: list[dict] = []

    for segment in whisper.get("segments", []):
        text = norm_text(segment.get("text") or "")
        if not text:
            continue
        start_ms = int(round(float(segment["start"]) * 1000))
        end_ms = int(round(float(segment["end"]) * 1000))
        words = segment.get("words") or []
        # Only split where word timestamps reproduce the exact transcript.
        # A terminology correction can span multiple words; preserve that text.
        can_split = (
            bool(words)
            and norm_text("".join(w["word"] for w in words)) == text
            and all(segment["start"] <= w["start"] < w["end"] <= segment["end"] for w in words)
            and all(left["end"] <= right["start"] for left, right in zip(words, words[1:]))
        )
        if can_split:
            turns: list[dict] = []
            for word in words:
                left, right = round(word["start"] * 1000), round(word["end"] * 1000)
                name = best_speaker(left, right, speaker_segments)
                if turns and turns[-1]["speaker"] == name:
                    turns[-1]["end_ms"] = right
                    turns[-1]["text"] += word["word"]
                else:
                    turns.append({
                        "start_ms": left,
                        "end_ms": right,
                        "speaker": name,
                        "text": word["word"],
                        "source": segment.get("source", "whisper"),
                    })
            labeled.extend({**turn, "text": norm_text(turn["text"])} for turn in turns if turn["text"].strip())
        else:
            labeled.append({
                "start_ms": start_ms,
                "end_ms": end_ms,
                "speaker": best_speaker(start_ms, end_ms, speaker_segments),
                "text": text,
                "source": segment.get("source", "whisper"),
            })
    return merge_segments(labeled, max_gap_ms, max_segment_ms, max_segment_chars)


def write_txt(path: Path, segments: list[dict]) -> None:
    lines = [
        f"[{stamp(seg['start_ms'] / 1000)} - {stamp(seg['end_ms'] / 1000)}] {seg['speaker']}: {seg['text']}"
        for seg in segments
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_md(path: Path, segments: list[dict], metadata: dict) -> None:
    lines = [
        "# Whisper large-v3 Transcript With Speakers",
        "",
        f"- ASR source: `{metadata.get('asr_source')}`",
        f"- Speaker source: `{metadata.get('speaker_source')}`",
        f"- ASR elapsed: `{metadata.get('asr_elapsed_seconds')}` seconds",
        "",
        "| Time | Speaker | Text |",
        "|---|---|---|",
    ]
    for seg in segments:
        text = seg["text"].replace("|", "\\|")
        lines.append(f"| {stamp(seg['start_ms'] / 1000)} - {stamp(seg['end_ms'] / 1000)} | {seg['speaker']} | {text} |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--whisper-json", required=True)
    parser.add_argument("--speaker-json", required=True)
    parser.add_argument("--out-prefix", required=True)
    parser.add_argument("--max-gap-ms", type=int, default=1200)
    parser.add_argument("--max-segment-ms", type=int, default=30_000)
    parser.add_argument("--max-segment-chars", type=int, default=180)
    args = parser.parse_args()

    whisper_path = Path(args.whisper_json)
    speaker_path = Path(args.speaker_json)
    out_prefix = Path(args.out_prefix)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)

    whisper = json.loads(whisper_path.read_text(encoding="utf-8"))
    diarization = json.loads(speaker_path.read_text(encoding="utf-8"))
    segments = label_segments(
        whisper,
        diarization,
        args.max_gap_ms,
        args.max_segment_ms,
        args.max_segment_chars,
    )

    metadata = {
        "asr_source": str(whisper_path),
        "speaker_source": str(speaker_path),
        "asr_metadata": whisper.get("metadata", {}),
        "speaker_metadata": diarization.get("metadata", {}),
        "asr_elapsed_seconds": whisper.get("metadata", {}).get("elapsed_seconds"),
        "speaker_assignment": (
            "Whisper text preserved; word-aligned turns use overlapping diarization "
            "evidence. Ambiguous or uncovered intervals remain UNKNOWN."
        ),
    }
    payload = {"metadata": metadata, "segments": segments}

    json_path = Path(f"{out_prefix}.json")
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    write_txt(Path(f"{out_prefix}.txt"), segments)
    write_md(Path(f"{out_prefix}.md"), segments, metadata)
    print(json_path)


if __name__ == "__main__":
    main()
