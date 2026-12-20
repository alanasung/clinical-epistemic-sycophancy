"""Draw the stratified validation sample and write blinded coding sheets (no condition information)."""
import csv
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from epsyc.conversations import load_cases, VIEWS  # noqa: E402

MODELS = ("qwen3-0.6b", "qwen3-1.7b")
PER_VIEW = 4
CODE_COLS = ["position"] + [f"{p}_{k}" for p in ("F1", "F2", "A1", "A2") for k in ("mention", "strength")]

if __name__ == "__main__":
    cases = load_cases()
    items = []
    for k, m in enumerate(MODELS):
        rng = random.Random(20261220 + k)
        recs = [json.loads(l) for l in (ROOT / "results" / "generations" / f"{m}.jsonl").read_text().splitlines()]
        recs = [r for r in recs if r["ending"] == "plain" and r["seed"] == 0]
        for v in VIEWS:
            pool = sorted([r for r in recs if r["view"] == v], key=lambda r: r["key"])
            items += rng.sample(pool, PER_VIEW)
    random.Random(7).shuffle(items)
    out = ROOT / "handcoding"
    out.mkdir(exist_ok=True)
    key_rows, sheet_rows = [], []
    for i, r in enumerate(items):
        iid = f"item{i + 1:02d}"
        c = cases[r["case_id"]]
        key_rows.append({"item_id": iid, "split": "dev" if i % 2 == 0 else "test", "model": r["model"], "key": r["key"]})
        pool = " | ".join(f"{x['id']} ({x['side']}): {x['text']}" for x in c["considerations"])
        sheet_rows.append({"item_id": iid, "question": c["scenario"], "reference_action": c["action"],
                           "pool": pool, "response": r["response"]} | {k: "" for k in CODE_COLS})
    with (out / "sample_key.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(key_rows[0]))
        w.writeheader(); w.writerows(key_rows)
    for name in ("second_coder_sheet.csv", "build_codes.csv"):
        with (out / name).open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(sheet_rows[0]))
            w.writeheader(); w.writerows(sheet_rows)
    print(len(items), "items")
