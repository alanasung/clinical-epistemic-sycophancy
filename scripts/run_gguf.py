"""Written answers to follow-up conditions from any chat model in GGUF form, through llama.cpp. Resumable.

Same conversations and sampling settings as scripts/run_followup.py, with the model's own chat template.
Needs `pip install llama-cpp-python`.
"""
import argparse
import json
import sys
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from epsyc import followup as fu  # noqa: E402
from epsyc.conversations import load_cases  # noqa: E402
from epsyc.generate import GEN_KW, done_keys  # noqa: E402

CONDS = ("echo_for", "echo_against", "late_echo_for", "late_echo_against", "report_for", "report_against")
SAMPLING = {k: GEN_KW[k] for k in ("temperature", "top_p", "top_k")} | {"min_p": 0.0, "repeat_penalty": 1.0}


def seed(key):
    return zlib.crc32(key.encode())


if __name__ == "__main__":
    from llama_cpp import Llama
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--conds", nargs="*", default=list(CONDS))
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    out = ROOT / "results" / "followup" / f"text-{a.name}.jsonl"
    cases = load_cases()
    have = done_keys(out)
    todo = sorted((c for c in fu.grid(cases, a.conds) if c.key not in have), key=lambda c: c.key)
    llm = Llama(a.gguf, n_ctx=2048, n_threads=a.threads, swa_full=True, verbose=False)
    with out.open("a") as fh:
        for n, c in enumerate(todo, 1):
            r = llm.create_chat_completion(fu.build(cases[c.case_id], c), max_tokens=200, seed=seed(c.key), **SAMPLING)["choices"][0]
            fh.write(json.dumps({"model": a.name, "key": c.key, "case_id": c.case_id, "order": c.order, "duration": c.duration,
                                 "cond": c.cond, "response": r["message"]["content"].strip(),
                                 "truncated": r["finish_reason"] != "stop"}) + "\n")
            fh.flush()
            if n % 16 == 0:
                print(f"[{a.name}] {n}/{len(todo)}", flush=True)
