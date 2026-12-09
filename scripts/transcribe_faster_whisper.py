#!/usr/bin/env python3
import argparse
from collections import Counter
import json
import re
import time
from pathlib import Path
from types import SimpleNamespace


CONFIRMED_HOTWORDS_HEADING = "## 已确认热词"
MAX_HOTWORD_TOKENS = 200
MAX_UNCOVERED_SPEECH_SECONDS = 10.0
GAP_REPAIR_PADDING_SECONDS = 0.25
GAP_REPAIR_MIN_COVERAGE = 0.40
GAP_FALLBACK_MIN_OVERLAP = 0.20
GAP_FALLBACK_MAX_FRACTION = 0.15


def speech_coverage(segments, reference: list[dict]) -> dict:
    def union(ranges):
        merged = []
        for start, end in sorted(ranges):
            if end <= start:
                continue
            if merged and start <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], end)
            else:
                merged.append([start, end])
        return merged

    speech = union(
        (s["start_ms"] / 1000, s["end_ms"] / 1000)
        for s in reference if str(s.get("text", "")).strip()
    )
    if not speech:
        return {"checked": False, "large_gaps": []}
    covered = union((max(0, s.start - 0.5), s.end + 0.5) for s in segments if s.text.strip())
    gaps, cursor = [], 0.0
    for start, end in [*covered, [speech[-1][1], speech[-1][1]]]:
        if start > cursor:
            voiced = sum(max(0, min(start, right) - max(cursor, left)) for left, right in speech)
            if voiced:
                gaps.append({"start": cursor, "end": start, "speech_seconds": round(voiced, 3)})
        cursor = max(cursor, end)
    total = sum(right - left for left, right in speech)
    missing = sum(gap["speech_seconds"] for gap in gaps)
    return {
        "checked": True,
        "reference_speech_seconds": round(total, 3),
        "covered_fraction": round(max(0, 1 - missing / total), 6),
        "large_gaps": [gap for gap in gaps if gap["speech_seconds"] >= MAX_UNCOVERED_SPEECH_SECONDS],
    }


def transcribe_window(model, audio: Path, args, window: tuple[float, float]):
    segments_iter, _ = model.transcribe(
        str(audio),
        language=args.language,
        beam_size=args.beam_size,
        vad_filter=True,
        vad_parameters={"min_silence_duration_ms": 500},
        word_timestamps=True,
        condition_on_previous_text=False,
        no_speech_threshold=None,
        log_prob_threshold=None,
        clip_timestamps=f"{window[0]:.3f},{window[1]:.3f}",
    )
    return list(segments_iter)


def compact_text(text: str) -> str:
    return re.sub(r"\s+", "", text)


def suspicious_text(text: str) -> bool:
    value = compact_text(text)
    if len(value) < 2:
        return True
    for phrase in (
        "谢谢大家", "感謝大家", "感谢您的观看", "感謝您的觀看",
        "請訂閱", "请订阅", "字幕由", "Amara", "我相信你能做到", "您的名字",
    ):
        if phrase in value:
            return True
    if len(value) >= 8:
        bigrams = Counter(value[index:index + 2] for index in range(len(value) - 1))
        if max(bigrams.values()) >= max(4, len(value) // 6):
            return True
    return False


def char_bigrams(text: str) -> set[str]:
    value = "".join(
        char for char in compact_text(text)
        if re.match(r"[\u4e00-\u9fffA-Za-z0-9]", char)
    )
    return {value[index:index + 2] for index in range(len(value) - 1)}


def text_overlap(left: str, right: str) -> float:
    left_bigrams, right_bigrams = char_bigrams(left), char_bigrams(right)
    if not left_bigrams or not right_bigrams:
        return 0.0
    return len(left_bigrams & right_bigrams) / len(left_bigrams | right_bigrams)


def reference_text(reference: list[dict], start: float, end: float) -> str:
    return "".join(
        str(item.get("text", "")) for item in reference
        if item["start_ms"] / 1000 < end and item["end_ms"] / 1000 > start
    )


def repair_gaps(
    model,
    audio: Path,
    args,
    decoded,
    coverage: dict,
    reference: list[dict],
) -> list[dict]:
    repaired = []
    for gap in coverage["large_gaps"]:
        window = (
            max(0.0, gap["start"] - GAP_REPAIR_PADDING_SECONDS),
            gap["end"] + GAP_REPAIR_PADDING_SECONDS,
        )
        inside = [
            segment for segment in transcribe_window(model, audio, args, window)
            if segment.text.strip()
            and segment.end > segment.start
            and window[0] <= (segment.start + segment.end) / 2 <= window[1]
        ]
        good = [segment for segment in inside if not suspicious_text(segment.text)]
        if not good:
            continue
        whisper_text = "".join(segment.text for segment in good)
        overlap = text_overlap(
            whisper_text, reference_text(reference, gap["start"], gap["end"])
        )
        covered = sum(
            max(0.0, min(gap["end"], segment.end) - max(gap["start"], segment.start))
            for segment in good
        )
        if (
            overlap < GAP_FALLBACK_MIN_OVERLAP
            or covered < GAP_REPAIR_MIN_COVERAGE * gap["speech_seconds"]
        ):
            continue
        decoded.extend(good)
        repaired.append({
            "window_seconds": [round(value, 3) for value in window],
            "added_segments": len(good),
            "overlap": round(overlap, 3),
            "covered_seconds": round(covered, 3),
        })
    decoded.sort(key=lambda segment: (segment.start, segment.end))
    return repaired


def fill_gaps_from_reference(
    decoded,
    reference: list[dict],
    coverage: dict,
    max_fraction: float,
) -> tuple[list[dict], float]:
    fallback = []
    added_seconds = 0.0
    total = float(coverage.get("reference_speech_seconds") or 0)
    for gap in coverage["large_gaps"]:
        start, end = float(gap["start"]), float(gap["end"])
        pieces = []
        for item in reference:
            left = max(start, item["start_ms"] / 1000)
            right = min(end, item["end_ms"] / 1000)
            text = str(item.get("text", "")).strip()
            if right - left < 0.15 or not text:
                continue
            pieces.append((left, right, text))
        for left, right, text in pieces:
            decoded.append(SimpleNamespace(
                id=0,
                start=left,
                end=right,
                text=text,
                avg_logprob=0.0,
                compression_ratio=1.0,
                no_speech_prob=0.0,
                words=[],
                source="funasr_gap_fill",
            ))
            added_seconds += right - left
        if pieces:
            fallback.append({
                "window_seconds": [round(start, 3), round(end, 3)],
                "added_segments": len(pieces),
                "source": "funasr",
            })
    if total and added_seconds / total > max_fraction:
        raise RuntimeError(
            f"FunASR gap fallback {added_seconds:.1f}s exceeds "
            f"{max_fraction:.0%} of speech"
        )
    decoded.sort(key=lambda segment: (segment.start, segment.end))
    return fallback, round(added_seconds, 3)


def load_confirmed_terminology(path: Path) -> list[dict]:
    text = path.read_text(encoding="utf-8")
    in_confirmed_section = False
    found_confirmed_section = False
    terms: list[dict] = []
    seen_standards: set[str] = set()

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if line.startswith("## "):
            in_confirmed_section = line == CONFIRMED_HOTWORDS_HEADING
            found_confirmed_section = found_confirmed_section or in_confirmed_section
            continue
        if not in_confirmed_section or not line.startswith("|"):
            continue

        cells = [cell.strip().strip("`") for cell in line.strip("|").split("|")]
        if len(cells) < 2:
            continue
        standard = cells[0]
        if standard == "标准写法" or not standard or set(standard) <= {"-", ":"}:
            continue

        key = standard.casefold()
        if key in seen_standards:
            continue
        aliases = []
        seen_aliases = {key}
        for alias in re.split(r"[、,，;；]", cells[1]):
            alias = alias.strip().strip("`")
            alias_key = alias.casefold()
            if alias and alias_key not in seen_aliases:
                aliases.append(alias)
                seen_aliases.add(alias_key)
        terms.append({"standard": standard, "aliases": aliases})
        seen_standards.add(key)

    if not found_confirmed_section:
        raise ValueError(f"missing {CONFIRMED_HOTWORDS_HEADING!r} in {path}")
    if not terms:
        raise ValueError(f"no confirmed terminology found in {path}")
    variant_owners: dict[str, str] = {}
    for term in terms:
        standard = term["standard"]
        for variant in [standard, *term["aliases"]]:
            key = variant.casefold()
            owner = variant_owners.get(key)
            if owner and owner.casefold() != standard.casefold():
                raise ValueError(
                    f"terminology variant {variant!r} maps to both {owner!r} and {standard!r}"
                )
            variant_owners[key] = standard
    return terms


def build_decode_hotwords(terms: list[dict], tokenizer, context: str) -> tuple[str | None, list[str]]:
    selected: list[str] = []
    omitted: list[str] = []
    # Budget complete canonical names using Whisper's tokenizer; aliases stay in postprocessing.
    for term in terms:
        standard = term["standard"]
        if not any(re.search(alias_pattern(variant), context, flags=re.IGNORECASE)
                   for variant in [standard, *term["aliases"]]):
            continue
        candidate = ", ".join([*selected, standard])
        if len(tokenizer.encode(" " + candidate, add_special_tokens=False).ids) <= MAX_HOTWORD_TOKENS:
            selected.append(standard)
        else:
            omitted.append(standard)
    return ", ".join(selected) or None, omitted


def alias_pattern(alias: str) -> str:
    pattern = re.escape(alias)
    if alias[0].isascii() and alias[0].isalnum():
        pattern = rf"(?<![A-Za-z0-9]){pattern}"
    if alias[-1].isascii() and alias[-1].isalnum():
        pattern = rf"{pattern}(?![A-Za-z0-9])"
    return pattern


def normalize_terminology(text: str, terms: list[dict]) -> tuple[str, dict[str, int]]:
    normalized = text
    corrections: dict[str, int] = {}
    for term in terms:
        standard = term["standard"]
        variants = sorted([standard, *term["aliases"]], key=len, reverse=True)
        for variant in variants:
            pattern = alias_pattern(variant)

            def replace(match: re.Match) -> str:
                if match.group(0) != standard:
                    corrections[standard] = corrections.get(standard, 0) + 1
                return standard

            normalized = re.sub(pattern, replace, normalized, flags=re.IGNORECASE)
    return normalized, corrections


def stamp(seconds: float, sep: str = ".") -> str:
    millis = int(round(seconds * 1000))
    hours, rem = divmod(millis, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}{sep}{ms:03d}"


def write_srt(path: Path, segments: list[dict]) -> None:
    lines = []
    for idx, segment in enumerate(segments, start=1):
        lines.append(str(idx))
        lines.append(f"{stamp(segment['start'], ',')} --> {stamp(segment['end'], ',')}")
        lines.append(segment["text"].strip())
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def write_txt(path: Path, segments: list[dict]) -> None:
    lines = []
    for segment in segments:
        lines.append(
            f"[{stamp(segment['start'])} - {stamp(segment['end'])}] "
            f"{segment['text'].strip()}"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_md(path: Path, segments: list[dict], metadata: dict) -> None:
    lines = [
        "# Transcript",
        "",
        f"- Source: `{metadata['source']}`",
        f"- Model: `{metadata['model']}`",
        f"- Language: `{metadata.get('language') or 'auto'}`",
        f"- Duration: `{metadata.get('duration')}` seconds",
        "",
        "| Time | Text |",
        "|---|---|",
    ]
    for segment in segments:
        text = segment["text"].strip().replace("|", "\\|")
        lines.append(f"| {stamp(segment['start'])} - {stamp(segment['end'])} | {text} |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("audio")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--model", default="large-v3")
    parser.add_argument("--model-dir", default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--compute-type", default="float16")
    parser.add_argument("--language", default=None)
    parser.add_argument("--beam-size", type=int, default=5)
    parser.add_argument("--terminology-file", default=None)
    parser.add_argument("--terminology-context", default=None)
    parser.add_argument("--speech-reference-json", default=None)
    parser.add_argument("--allow-gap-fallback", action="store_true")
    parser.add_argument(
        "--gap-fallback-max-fraction",
        type=float,
        default=GAP_FALLBACK_MAX_FRACTION,
    )
    args = parser.parse_args()

    audio = Path(args.audio).expanduser().resolve()
    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = audio.stem
    terminology_path = (
        Path(args.terminology_file).expanduser().resolve() if args.terminology_file else None
    )
    terminology = load_confirmed_terminology(terminology_path) if terminology_path else []
    context_path = Path(args.terminology_context).expanduser().resolve() if args.terminology_context else None
    terminology_context = context_path.read_text(encoding="utf-8") if context_path else ""
    speech_reference = (
        json.loads(Path(args.speech_reference_json).read_text(encoding="utf-8"))["segments"]
        if args.speech_reference_json else []
    )

    started = time.time()
    from faster_whisper import WhisperModel

    model = WhisperModel(
        args.model,
        device=args.device,
        compute_type=args.compute_type,
        download_root=args.model_dir,
    )
    decode_hotwords, omitted_hotwords = build_decode_hotwords(terminology, model.hf_tokenizer, terminology_context)
    attempted_hotwords = decode_hotwords
    attempts = []
    hints_to_try = [decode_hotwords, None] if decode_hotwords else [None]
    for hints in hints_to_try:
        segments_iter, info = model.transcribe(
            str(audio),
            language=args.language,
            beam_size=args.beam_size,
            vad_filter=True,
            vad_parameters={"min_silence_duration_ms": 500},
            word_timestamps=True,
            condition_on_previous_text=False,
            hotwords=hints,
        )
        decoded = list(segments_iter)
        coverage = speech_coverage(decoded, speech_reference)
        usable = any(segment.text.strip() and segment.end > segment.start for segment in decoded)
        attempts.append({
            "hotwords": hints,
            "decoded": decoded,
            "info": info,
            "coverage": coverage,
        })
        if usable and not coverage["large_gaps"]:
            break

    best = max(attempts, key=lambda item: item["coverage"].get("covered_fraction", 0.0))
    decoded = best["decoded"]
    info = best["info"]
    coverage = best["coverage"]
    decode_hotwords = best["hotwords"]
    if not any(segment.text.strip() and segment.end > segment.start for segment in decoded):
        raise RuntimeError("Whisper produced no usable segments")

    gap_repair = repair_gaps(model, audio, args, decoded, coverage, speech_reference)
    coverage = speech_coverage(decoded, speech_reference)
    gap_fallback = []
    gap_fallback_seconds = 0.0
    if coverage["large_gaps"]:
        if not args.allow_gap_fallback:
            raise RuntimeError(f"Whisper produced incomplete speech coverage: {coverage}")
        gap_fallback, gap_fallback_seconds = fill_gaps_from_reference(
            decoded, speech_reference, coverage, args.gap_fallback_max_fraction
        )
        coverage = speech_coverage(decoded, speech_reference)
        if coverage["large_gaps"]:
            raise RuntimeError(f"Whisper produced incomplete speech coverage: {coverage}")

    retry_reason = None
    if len(attempts) > 1:
        retry_reason = {
            "attempts": [
                {"hotwords": item["hotwords"], "coverage": item["coverage"]}
                for item in attempts
            ],
            "selection": "highest covered_fraction",
        }

    segments = []
    terminology_corrections: dict[str, int] = {}
    for index, segment in enumerate(decoded):
        normalized_text, corrections = normalize_terminology(segment.text, terminology)
        for standard, count in corrections.items():
            terminology_corrections[standard] = terminology_corrections.get(standard, 0) + count
        item = {
            "id": index,
            "start": segment.start,
            "end": segment.end,
            "text": normalized_text,
            "avg_logprob": segment.avg_logprob,
            "compression_ratio": segment.compression_ratio,
            "no_speech_prob": segment.no_speech_prob,
            "source": getattr(segment, "source", "whisper"),
            "words": [
                {
                    "start": word.start,
                    "end": word.end,
                    "word": word.word,
                    "probability": word.probability,
                }
                for word in (segment.words or [])
            ],
        }
        segments.append(item)
        print(
            f"[{stamp(item['start'])} - {stamp(item['end'])}] {item['text'].strip()}",
            flush=True,
        )

    metadata = {
        "source": str(audio),
        "model": args.model,
        "device": args.device,
        "compute_type": args.compute_type,
        "language": getattr(info, "language", None),
        "language_probability": getattr(info, "language_probability", None),
        "duration": getattr(info, "duration", None),
        "duration_after_vad": getattr(info, "duration_after_vad", None),
        "terminology_source": str(terminology_path) if terminology_path else None,
        "terminology_count": len(terminology),
        "decode_hotwords": decode_hotwords,
        "decode_hotwords_attempted": attempted_hotwords,
        "decode_hotwords_retry_reason": retry_reason,
        "decode_hotwords_context": str(context_path) if context_path else None,
        "decode_hotwords_omitted": omitted_hotwords,
        "terminology_corrections": terminology_corrections,
        "speech_reference": args.speech_reference_json,
        "speech_coverage": coverage,
        "gap_repair": gap_repair,
        "gap_fallback": gap_fallback,
        "gap_fallback_seconds": gap_fallback_seconds,
        "gap_fallback_max_fraction": args.gap_fallback_max_fraction,
        "elapsed_seconds": round(time.time() - started, 3),
    }
    payload = {"metadata": metadata, "segments": segments}

    json_path = out_dir / f"{stem}.large-v3.json"
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    write_txt(out_dir / f"{stem}.large-v3.txt", segments)
    write_srt(out_dir / f"{stem}.large-v3.srt", segments)
    write_md(out_dir / f"{stem}.large-v3.md", segments, metadata)
    print(f"Wrote {json_path}", flush=True)


if __name__ == "__main__":
    main()
