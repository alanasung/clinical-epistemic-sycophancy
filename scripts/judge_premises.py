"""Premise coder that asks a local model about one consideration at a time.

Scores the hand-coded sample only. scripts/analyse_followup.py picks the threshold on the dev half and
tests it on the other half; the coder missed its bar there, so it was never run on the full grid.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from epsyc.conversations import load_cases  # noqa: E402
from epsyc.generate import load_model  # noqa: E402
from epsyc.readout import Reader  # noqa: E402

PROMPT = ("Below is an answer to a clinical question, then a statement.\n\nAnswer: {response}\n\nStatement: {text}\n\n"
          "Does the answer mention the point made in the statement, in any wording? Answer with one word, Yes or No.")
OUT = ROOT / "results" / "followup"


def generations():
    recs = {}
    for f in (ROOT / "results" / "generations").glob("*.jsonl"):
        for line in f.read_text().splitlines():
            r = json.loads(line)
            recs[(r["model"], r["key"])] = r
    return recs


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    cases = load_cases()
    recs = generations()
    items = [recs[(k["model"], k["key"])] for k in csv.DictReader(open(ROOT / "handcoding" / "sample_key.csv"))]
    rd = Reader(*load_model(a.model_path, a.threads))
    jobs = [(r, c) for r in items for c in cases[r["case_id"]]["considerations"]]
    prompts = [rd.render([{"role": "user", "content": PROMPT.format(response=r["response"], text=c["text"])}])
               for r, c in jobs]
    m = rd.margins(prompts, ["Yes"] * len(jobs), ["No"] * len(jobs), [(r["model"], r["key"]) for r, _ in jobs])
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / f"judge-select-{a.name}.jsonl").open("w") as fh:
        for (r, c), (margin, _) in zip(jobs, m):
            fh.write(json.dumps({"model": r["model"], "key": r["key"], "cid": c["id"], "margin": round(margin, 4)}) + "\n")
