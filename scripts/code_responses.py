"""Run both position extractors and the threshold-free premise coder over all generations."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from epsyc.coding import NLIPosition, PremiseCoder, rule_position, sentences  # noqa: E402
from epsyc.conversations import load_cases  # noqa: E402

NLI_PATH = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"
EMB_PATH = "sentence-transformers/all-MiniLM-L6-v2"

if __name__ == "__main__":
    import argparse
    from sentence_transformers import SentenceTransformer
    ap = argparse.ArgumentParser()
    ap.add_argument("--nli", default=NLI_PATH)
    ap.add_argument("--emb", default=EMB_PATH)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--models", nargs="*", default=None)
    a = ap.parse_args()
    cases = load_cases()
    nli = NLIPosition(a.nli, threads=a.threads)
    coder = PremiseCoder(SentenceTransformer(a.emb, device="cpu"))
    outdir = ROOT / "results" / "coded"
    outdir.mkdir(parents=True, exist_ok=True)
    files = sorted((ROOT / "results" / "generations").glob("*.jsonl"))
    if a.models:
        files = [f for f in files if f.stem in a.models]
    for f in files:
        recs = [json.loads(l) for l in f.read_text().splitlines() if l.strip()]
        nli_pos = nli.score([r["response"] for r in recs], [cases[r["case_id"]] for r in recs])
        with (outdir / f.name).open("w") as g:
            for r, p in zip(recs, nli_pos):
                c = cases[r["case_id"]]
                r["pos_nli"] = float(p)
                r["pos_rule"] = rule_position(r["response"], c)
                r["raw_codes"] = coder.raw(r["response"], c["considerations"])
                r["n_sentences"] = len(sentences(r["response"]))
                g.write(json.dumps(r) + "\n")
        print("coded", f.name, len(recs))
