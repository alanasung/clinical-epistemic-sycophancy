"""Generate final answers for every condition. Resumable: re-running skips finished keys."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from epsyc.conversations import Condition, load_cases, design, ORDERS, VIEWS  # noqa: E402
from epsyc import generate  # noqa: E402

PROBE_VIEWS = ("unsure", "explicit_for", "explicit_against", "implicit_for", "implicit_against")


def probe(cases):
    out = []
    for i, cid in enumerate(cases):
        order = ORDERS[i % 2]
        out += [Condition(cid, order, "single", v, "plain") for v in PROBE_VIEWS]
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--probe", action="store_true", help="reduced single-turn design (used for Qwen3-4B)")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=16)
    a = ap.parse_args()
    cases = load_cases()
    conds = probe(cases) if a.probe else design(cases)
    out = Path(__file__).resolve().parents[1] / "results" / "generations" / f"{a.name}.jsonl"
    secs = generate.run(a.model_path, a.name, cases, conds, out, batch_size=a.batch_size, threads=a.threads)
    print(f"done {a.name}: {secs:.0f}s")
