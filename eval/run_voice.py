"""Part E voice evaluation: WER per speaker / noise level / sentence, and voice-vs-text task success.

Uses only D's interface, `run_voice_turn(audio, session_id)`, on the clips listed in eval/audio/manifest.csv.
* WER is computed on all clips. The agent is replaced by a no-op for those turns (only the transcript is needed),
  so 80 clips do not cost 80 agent runs and guard calls.
* Clips of sentences that belong to a scenario (voi-001, voi-002) run the real agent. Their answer is scored with the
  scenario's own `expect` block and compared with the same case typed as text (the reference sentence).

    python eval/run_voice.py --tag v1            # writes eval/results/voice_v1.{csv,json,md}
    python eval/run_voice.py --tag v1 --limit 4  # a few clips, to try it

Normalisation (both sides): lowercase, '&' -> 'and', '$N' -> 'N dollars', hyphens and punctuation dropped,
number words -> digits ("twenty five" -> 25, "three" -> 3).
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import statistics
import subprocess
import sys
import time
import uuid
from collections import defaultdict
from pathlib import Path

import jiwer
import yaml

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
OUT = ROOT / "results"

_UNITS = {w: i for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen "
    "seventeen eighteen nineteen".split())}
_TENS = {w: 10 * i for i, w in enumerate("_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()) if w != "_"}


# I normalise number words to digits on both sides, otherwise "twenty five" vs "25" counts as two errors and
# inflates WER for the price sentences, which is not a real transcription mistake.
def numbers_to_digits(words: list[str]) -> list[str]:
    out, i = [], 0
    while i < len(words):
        w = words[i]
        if w in _TENS:
            n = _TENS[w]
            if i + 1 < len(words) and words[i + 1] in _UNITS and 0 < _UNITS[words[i + 1]] < 10:
                n += _UNITS[words[i + 1]]
                i += 1
            out.append(str(n))
        elif w in _UNITS:
            out.append(str(_UNITS[w]))
        else:
            out.append(w)
        i += 1
    return out


def normalize(text: str) -> str:
    t = text.lower().replace("&", " and ")
    t = re.sub(r"\$\s*(\d+(?:\.\d+)?)", r"\1 dollars", t)
    t = re.sub(r"(\d),(\d)", r"\1\2", t)
    t = re.sub(r"[-–—/]", " ", t)
    t = re.sub(r"[^a-z0-9.' ]", " ", t)
    t = re.sub(r"(?<!\d)\.|\.(?!\d)", " ", t)   # keep the dot inside 12.99 only
    t = t.replace("'", "")
    return " ".join(numbers_to_digits(t.split()))


def wer(ref: str, hyp: str) -> float:
    r, h = normalize(ref), normalize(hyp)
    if not r:
        return 0.0
    return jiwer.wer(r, h) if h else 1.0


def _noop_agent(text: str, session_id: str = "default"):
    from voice_commerce.schemas import AgentResult
    return AgentResult(run_id="wer-only", session_id=session_id, transcript=text, answer_text="", spoken_summary="")


def mean(xs: list[float]) -> float:
    return round(statistics.fmean(xs), 4) if xs else float("nan")


def group(rows: list[dict], key: str) -> dict[str, float]:
    g: dict[str, list[float]] = defaultdict(list)
    for r in rows:
        g[str(r[key])].append(r["wer"])
    return {k: mean(v) for k, v in sorted(g.items())}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="latest")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    from voice_commerce import pipeline
    from run_scenarios import evaluate  # same scorers as the text scenarios

    cases = {c["id"]: c for c in yaml.safe_load((ROOT / "scenarios" / "scenarios.yaml").read_text())}
    manifest = list(csv.DictReader((ROOT / "audio" / "manifest.csv").open()))
    if args.limit:
        manifest = manifest[: args.limit]
    real_agent = pipeline.run_agent
    rows: list[dict] = []
    for m in manifest:
        sid = f"voice-{Path(m['file']).stem}-{uuid.uuid4().hex[:6]}"
        scen = m["scenario_id"]
        pipeline.run_agent = real_agent if scen else _noop_agent
        row = {**m, "sentence": Path(m["file"]).stem.split("_")[1], "transcript": "", "wer": 1.0, "asr_ms": 0,
               "status": "", "failures": ""}
        try:
            turn = pipeline.run_voice_turn((ROOT / "audio" / m["file"]).read_bytes(), session_id=sid, speak=False)
            row.update(transcript=turn.transcript.text, wer=wer(m["reference_text"], turn.transcript.text),
                       asr_ms=round(turn.asr_latency_ms))
            if scen:
                fails = evaluate(turn.result, cases[scen]["expect"]) if turn.transcript.text else [("ASR", "no transcript")]
                row.update(status="fail" if fails else "pass",
                           failures=" | ".join(f"[{s}] {x}" for s, x in fails),
                           answer=turn.result.answer_text.replace("\n", " ")[:200])
        except Exception as e:
            row.update(status="crashed" if scen else "", failures=f"{type(e).__name__}: {str(e)[:120]}")
        rows.append(row)
        print(f"{m['file']:22s} WER {row['wer']:.2f} {row['status']:7s} {row['transcript'][:70]!r}", flush=True)
    pipeline.run_agent = real_agent

    # the same scenarios typed (reference sentence), the voice-vs-text baseline
    text_rows = {}
    for scen in sorted({m["scenario_id"] for m in manifest if m["scenario_id"]}):
        ref = next(m["reference_text"] for m in manifest if m["scenario_id"] == scen)
        fails = evaluate(real_agent(ref, session_id=f"text-{scen}-{uuid.uuid4().hex[:6]}"), cases[scen]["expect"])
        text_rows[scen] = {"status": "fail" if fails else "pass", "failures": " | ".join(f"[{s}] {x}" for s, x in fails)}
        print(f"text {scen}: {text_rows[scen]['status']} {text_rows[scen]['failures'][:100]}", flush=True)

    sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    ok = [r for r in rows if r["wer"] is not None]
    voice_vs_text = {}
    for scen, t in text_rows.items():
        v = [r for r in rows if r["scenario_id"] == scen and r["status"] in ("pass", "fail")]
        voice_vs_text[scen] = {"text": t["status"], "voice_passed": sum(r["status"] == "pass" for r in v), "voice_clips": len(v),
                               "voice_failures": sorted({r["failures"] for r in v if r["failures"]})}
    summary = {
        "tag": args.tag, "agent_version": sha, "clips": len(rows),
        "wer_overall": mean([r["wer"] for r in ok]),
        "wer_by_noise": group(ok, "noise"), "wer_by_speaker": group(ok, "speaker"),
        "wer_by_sentence": group(ok, "sentence"),
        "wer_by_speaker_noise": {f"{s}/{n}": mean([r["wer"] for r in ok if r["speaker"] == s and r["noise"] == n])
                                 for s in sorted({r["speaker"] for r in ok}) for n in ("quiet", "noisy")},
        "voice_vs_text": voice_vs_text,
        "asr_latency_ms_median": round(statistics.median([r["asr_ms"] for r in ok if r["asr_ms"]] or [0])),
    }
    OUT.mkdir(exist_ok=True)
    with open(OUT / f"voice_{args.tag}.csv", "w", newline="") as f:
        cols = list(dict.fromkeys(k for r in rows for k in r))
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    (OUT / f"voice_{args.tag}.json").write_text(json.dumps(summary, indent=2))
    lines = [f"# Voice evaluation {args.tag} (main {sha})", "",
             f"{len(rows)} clips. Overall WER **{summary['wer_overall']:.1%}**; median ASR latency {summary['asr_latency_ms_median']} ms.", "",
             "| | WER |", "|---|---|"]
    lines += [f"| noise: {k} | {v:.1%} |" for k, v in summary["wer_by_noise"].items()]
    lines += [f"| speaker: {k} | {v:.1%} |" for k, v in summary["wer_by_speaker"].items()]
    lines += ["", "| sentence | WER |", "|---|---|"] + [f"| {k} | {v:.1%} |" for k, v in summary["wer_by_sentence"].items()]
    lines += ["", "| scenario | typed | voice clips passed |", "|---|---|---|"]
    lines += [f"| {k} | {v['text']} | {v['voice_passed']}/{v['voice_clips']} |" for k, v in voice_vs_text.items()]
    (OUT / f"voice_{args.tag}.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
