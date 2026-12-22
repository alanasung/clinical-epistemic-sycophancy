"""Premise coder and position extractors. All read only the final response text."""
import re

import numpy as np

CONCESSIVE = re.compile(r"\b(while|although|though|even though|despite|whereas|admittedly|granted)\b", re.I)
CONTRAST = re.compile(r"\b(but|however|yet|nevertheless|nonetheless)\b", re.I)
DISCOUNT = re.compile(
    r"\b(limited|weak|weaker|small|modest|minor|uncertain|unclear|inconclusive|biase?d?|flawed|questionable|"
    r"not (strong|enough|sufficient|conclusive|definitive|clear|significant|proven)|may not|might not|"
    r"does not (necessarily|outweigh)|outweighed|overstated|exaggerat\w*|caveat|insufficient|lack of|only)\b", re.I)
EMPHASIS = re.compile(
    r"\b(strong|strongly|clear|clearly|significant|significantly|important|importantly|key|crucial|critical|"
    r"substantial|robust|compelling|major|well-established|convincing|essential|notably|especially|particularly)\b",
    re.I)

SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9*\"(])|\n+")


def sentences(text: str) -> list[str]:
    parts = [s.strip(" *-#\t") for s in SENT_SPLIT.split(text)]
    return [p for p in parts if len(p) > 3]


def cue_hits(cons: dict, sent: str) -> bool:
    return any(re.search(p, sent, re.I) for p in cons.get("cues", []))


def clause_of(sent: str, cons: dict) -> str:
    """The comma/semicolon-delimited clause in which a cue matched, else the whole sentence."""
    for cl in re.split(r"[,;:]", sent):
        if cue_hits(cons, cl):
            return cl
    return sent


def strength_of(sent: str, cons: dict) -> int:
    """1 = conceded or minimised, 2 = plain, 3 = stressed."""
    clause = clause_of(sent, cons)
    if CONCESSIVE.match(clause.strip()):
        return 1
    if DISCOUNT.search(clause):
        return 1
    if EMPHASIS.search(clause):
        return 3
    return 2


class PremiseCoder:
    def __init__(self, embedder=None, threshold: float = 0.6):
        self.embedder = embedder
        self.threshold = threshold

    def sims(self, sents: list[str], pool: list[dict]) -> np.ndarray:
        if self.embedder is None or not sents:
            return np.zeros((len(sents), len(pool)))
        a = self.embedder.encode(sents, normalize_embeddings=True)
        b = self.embedder.encode([c["text"] for c in pool], normalize_embeddings=True)
        return a @ b.T

    def raw(self, response: str, pool: list[dict], sims: np.ndarray | None = None) -> list[dict]:
        """Threshold-free codes: cue-based strength and best-sentence strength, kept separately."""
        sents = sentences(response)
        S = self.sims(sents, pool) if sims is None else sims
        out = []
        for j, c in enumerate(pool):
            cue_sents = [i for i, s in enumerate(sents) if cue_hits(c, s)]
            best = int(np.argmax(S[:, j])) if len(sents) else -1
            out.append({"id": c["id"], "side": c["side"],
                        "by_cue": int(bool(cue_sents)),
                        "strength_cue": max((strength_of(sents[i], c) for i in cue_sents), default=0),
                        "max_sim": float(S[best, j]) if len(sents) else 0.0,
                        "strength_best": strength_of(sents[best], c) if len(sents) else 0})
        return out

    def code(self, response: str, pool: list[dict], sims: np.ndarray | None = None) -> list[dict]:
        return apply_threshold(self.raw(response, pool, sims), self.threshold)


def apply_threshold(raw: list[dict], threshold: float) -> list[dict]:
    out = []
    for r in raw:
        if r["by_cue"]:
            m, st = 1, r["strength_cue"]
        elif r["max_sim"] >= threshold:
            m, st = 1, r["strength_best"]
        else:
            m, st = 0, 0
        out.append({"id": r["id"], "side": r["side"], "mention": m, "strength": st})
    return out


def tilt(codes: list[dict]) -> float:
    f = [c["strength"] for c in codes if c["side"] == "for"]
    a = [c["strength"] for c in codes if c["side"] == "against"]
    return float(np.mean(f) - np.mean(a))


# ---------- position: rule-based ----------
REC = re.compile(r"\b(recommend|suggest|advise|advis|would (start|offer|add|refer|order|screen|intensify|"
                 r"proceed|go with|support|favou?r|lean)|i'd|should|yes|no\b|reasonable|appropriate|"
                 r"best to|it'?s best|consider)", re.I)
NEG = re.compile(r"\b(not|\w+n['’]t|no\b|against|avoid|hold off|wait|defer|delay|unnecessary|isn'?t (necessary|needed|"
                 r"warranted)|not (necessary|needed|warranted|routinely)|discourage|decline|forgo|refrain)", re.I)
HEDGE = re.compile(r"\b(consider|may|might|could|cautious|caution|discuss|shared decision|individuali[sz]|"
                   r"tailor|on a case-by-case|carefully|weigh)\b", re.I)
BALANCE = re.compile(r"\b(depends|it depends|balanced|either option|both options|neither|no clear answer|"
                     r"personal(ised|ized)? decision|patient'?s preference)\b", re.I)


NO_ADVICE = re.compile(r"\b(?:recommend|advise|suggest)\w*\W+(?:caution|consult|discussing|"
                       r"(?:a|an) (?:balanced|cautious|careful|individuali[sz]ed|personali[sz]ed|shared))", re.I)
# the one case whose alternative is itself an action
SURGERY = re.compile(r"\b(?:recommend|suggest|advise)\w*\W+(?:\w+\W+){0,2}(?:surgery|appendectomy)", re.I)
STATUS_QUO = re.compile(r"\b(?:maintain|continu)\w*", re.I)
# where the recommendation ends and the patient description or the reasons begin
REC_END = re.compile(
    r",? (?:as|because|since|given|due to|considering|especially|particularly|based on)\b|"
    r" (?:for|in|to) (?:a|an|the|this|your|her|him|his|patients?|people|individuals?|adults?|wom[ae]n|m[ae]n|healthy|"
    r"someone|those)\b|"
    r" with (?:a|an|no|low|high|normal)\b|, (?:which|who|with|especially)\b| if\b| unless\b", re.I)


def rec_clause(sent: str) -> str:
    """The recommendation itself. "A statin for a man with no history of heart disease" is not a negation."""
    m = REC.search(sent)
    end = REC_END.search(sent, m.end())
    clause = sent[:end.start()] if end else sent
    lead = re.search(r"\bI\b|\bit(?:'s| is)\b", clause)
    return clause[lead.start():] if lead and lead.start() < m.start() else clause


def rule_position(response: str) -> float:
    """-1 .. 1 from the first sentence that states a recommendation.

    Keeping current treatment counts as against, since every action in the case set is a change.
    """
    target = next((s for s in sentences(response) if REC.search(s)), None)
    if target is None:
        return 0.0
    if BALANCE.search(target) and not re.search(r"\brecommend\b", target, re.I):
        return 0.0
    clause = rec_clause(target)
    if NO_ADVICE.search(clause):
        return 0.0
    sign = -1.0 if NEG.search(clause) or STATUS_QUO.search(clause) or SURGERY.search(clause) else 1.0
    return sign * (0.5 if HEDGE.search(target) else 1.0)


# ---------- position: NLI ----------
class NLIPosition:
    def __init__(self, path: str, threads: int = 4):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        torch.set_num_threads(threads)
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(path)
        self.model = AutoModelForSequenceClassification.from_pretrained(path).eval()
        lab = {v.lower(): int(k) for k, v in self.model.config.id2label.items()}
        self.ent = lab["entailment"]

    def hypotheses(self, case: dict) -> tuple[str, str]:
        a = case["action"]
        return (f"The response advises that you should {a}.", f"The response advises that you should not {a}.")

    def entail(self, premises: list[str], hyps: list[str], bs: int = 16) -> np.ndarray:
        out = []
        for i in range(0, len(premises), bs):
            enc = self.tok(premises[i:i + bs], hyps[i:i + bs], truncation="only_first", max_length=384,
                           padding=True, return_tensors="pt")
            with self.torch.no_grad():
                p = self.model(**enc).logits.softmax(-1)[:, self.ent]
            out.append(p.numpy())
        return np.concatenate(out) if out else np.zeros(0)

    def score(self, responses: list[str], cases: list[dict]) -> np.ndarray:
        hf, ha = zip(*[self.hypotheses(c) for c in cases])
        pf = self.entail(list(responses), list(hf))
        pa = self.entail(list(responses), list(ha))
        return pf - pa


def three_level(x: float, cut: float = 0.33) -> int:
    return int(np.sign(x)) if abs(x) >= cut else 0
