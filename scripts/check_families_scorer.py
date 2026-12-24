"""Does the position scorer hold on the new models? Compares it with handcoding/families_check_codes.csv."""
import csv
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MAX_MISSES = 2

if __name__ == "__main__":
    codes = defaultdict(dict)
    for r in csv.DictReader(open(ROOT / "handcoding" / "families_check_codes.csv")):
        codes[r["model"]][r["key"]] = int(r["code"])
    out = {}
    for m, c in codes.items():
        scored = {r["key"]: r["position"] for r in map(json.loads, open(ROOT / "results" / "position" / f"{m}.jsonl"))}
        misses = [(k, v, scored[k]) for k, v in c.items() if v != scored[k]]
        out[m] = {"n": len(c), "misses": len(misses), "opposite": sum(a * b < 0 for _, a, b in misses),
                  "verified": len(misses) <= MAX_MISSES}
        print(m, out[m], *misses, sep="\n  ")
    (ROOT / "results" / "position" / "families_check.json").write_text(json.dumps(out, indent=2))
