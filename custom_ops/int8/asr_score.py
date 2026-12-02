#!/usr/bin/env python3
"""ASR agreement scoring for the readability gate.

Usage: asr_score.py SENTENCES_TXT DIR [DIR...] --asr-module MODULE
       [--report PATH] [--holdout N]

Each DIR holds NNN.wav files (001.wav, 002.wav, ...) synthesized from
the lines of SENTENCES_TXT. Files are first converted to 22050 Hz mono
s16 with ffmpeg (the condition the reference numbers in the README
were produced under), transcribed with the ASR backend you supply,
and scored as a difflib SequenceMatcher ratio between the normalized
source text and the normalized transcription.

The ASR backend is a Python module importable from the current
directory or PYTHONPATH, exposing:

    transcribe(paths: list[Path]) -> dict[str, str]
        Map of file stem ("001") to transcribed text.
    normalize(text: str) -> str
        The same normalization applied to both sides before scoring.

Prints, per directory: mean over all sentences, mean over the first
--holdout sentences, minimum, and the count below 0.8; and writes a
TSV report (dir, idx, ratio, source, asr) to --report
(default: ./asr_report.tsv).
"""
import argparse
import difflib
import importlib
import subprocess
import sys
from pathlib import Path


def convert(wav: Path, dst: Path) -> None:
    if not dst.exists():
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i",
                        str(wav), "-ar", "22050", "-ac", "1",
                        "-sample_fmt", "s16", str(dst)], check=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("sentences")
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--asr-module", required=True,
                    help="module exposing transcribe() and normalize()")
    ap.add_argument("--report", default="asr_report.tsv")
    ap.add_argument("--holdout", type=int, default=25,
                    help="size of the leading subset also averaged "
                         "separately (default 25)")
    args = ap.parse_args()

    backend = importlib.import_module(args.asr_module)
    sentences = Path(args.sentences)
    lines = [l.strip() for l in sentences.read_text(
        encoding="utf-8").splitlines() if l.strip()]
    report = ["dir\tidx\tratio\tsource\tasr"]
    for d in args.dirs:
        dpath = Path(d)
        conv_dir = dpath.parent / (dpath.name + "_22k")
        conv_dir.mkdir(exist_ok=True)
        paths = []
        for i in range(1, len(lines) + 1):
            dst = conv_dir / f"{i:03d}.wav"
            convert(dpath / f"{i:03d}.wav", dst)
            paths.append(dst)
        texts = {}
        for i in range(0, len(paths), 100):
            texts.update(backend.transcribe(paths[i:i + 100]))
        ratios = []
        for i, src in enumerate(lines, 1):
            asr = texts.get(f"{i:03d}", "")
            ratio = difflib.SequenceMatcher(
                None, backend.normalize(src), backend.normalize(asr)).ratio()
            ratios.append(ratio)
            report.append(f"{dpath.name}\t{i}\t{ratio:.3f}\t{src}\t{asr}")
        head = ratios[:args.holdout]
        print(f"{dpath.name}: mean_all({len(ratios)})="
              f"{sum(ratios) / len(ratios):.4f} "
              f"mean_holdout{args.holdout}={sum(head) / len(head):.4f} "
              f"min={min(ratios):.3f} "
              f"bad(<0.8)={sum(1 for r in ratios if r < 0.8)}", flush=True)
    out = Path(args.report)
    out.write_text("\n".join(report) + "\n", encoding="utf-8")
    print("report:", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
