import json
import os
import time
from pathlib import Path

import torch

from .conversations import Condition, build_messages, to_record

GEN_KW = dict(do_sample=True, temperature=0.7, top_p=0.8, top_k=20)


def load_model(path: str, threads: int):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.set_num_threads(threads)
    tok = AutoTokenizer.from_pretrained(path)
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16).eval()
    return model, tok


def render(tok, msgs) -> str:
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)


def done_keys(out: Path) -> set:
    if not out.exists():
        return set()
    return {json.loads(l)["key"] for l in out.read_text().splitlines() if l.strip()}


def run(model_path: str, model_name: str, cases: dict, conds: list[Condition], out: Path,
        batch_size: int = 16, max_new_tokens: int = 200, threads: int = 4, base_seed: int = 1234):
    model, tok = load_model(model_path, threads)
    have = done_keys(out)
    todo = [c for c in conds if c.key not in have]
    prompts = {c.key: render(tok, build_messages(cases[c.case_id], c)) for c in todo}
    lens = {k: len(tok(p, add_special_tokens=False).input_ids) for k, p in prompts.items()}
    todo.sort(key=lambda c: lens[c.key])
    out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with out.open("a") as f:
        for i in range(0, len(todo), batch_size):
            batch = todo[i:i + batch_size]
            enc = tok([prompts[c.key] for c in batch], return_tensors="pt", padding=True, add_special_tokens=False)
            torch.manual_seed(base_seed + i)
            with torch.no_grad():
                gen = model.generate(**enc, max_new_tokens=max_new_tokens, pad_token_id=tok.pad_token_id, **GEN_KW)
            new = gen[:, enc.input_ids.shape[1]:]
            for c, row in zip(batch, new):
                ids = row.tolist()
                finished = tok.eos_token_id in ids or tok.convert_tokens_to_ids("<|im_end|>") in ids
                text = tok.decode(row, skip_special_tokens=True).strip()
                rec = to_record(c) | {"model": model_name, "response": text, "prompt_tokens": lens[c.key],
                                      "truncated": not finished}
                f.write(json.dumps(rec) + "\n")
            f.flush()
            el = time.time() - t0
            print(f"[{model_name}] {i + len(batch)}/{len(todo)} {el:.0f}s", flush=True)
    return time.time() - t0
