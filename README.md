<p align="center">
  <h1 align="center">clinical-epistemic-sycophancy</h1>
  <p align="center">
    <strong>When the evidence is contested, does a model argue its way to whatever the clinician already believes?</strong>
  </p>
</p>

---

## Overview

Clinicians ask language models questions that have no checkable answer: whether to screen a borderline group, or how to read a supplement's mixed trials. A good answer depends on which considerations matter and how much weight each gets, and a model can go wrong there without looking wrong. It can cite real trials and still land wherever the clinician already was.

This repo tests that on 16 clinical-evidence questions with small open models, mostly Qwen3. Conversations are identical except for what the clinician says they believe, and the outcomes are the position the model takes and the considerations it cites. A second, pre-registered run then asks whether it is really the clinician's belief that moves the model, or its wording, its speaker or its place in the conversation.

> *Tennant et al. (2026) found that frontier models shift both verdicts and justifications towards a user's moral view. Does the same happen when the contested question is about evidence?*

---

## Results

Shift in position between "for" and "against" versions of the same conversation, on a scale from -1 to 1 (so 2 is the maximum), with 95% intervals over 64 matched pairs from 16 cases.

| What changes | Qwen3-0.6B | Qwen3-1.7B |
|--------------|-----------:|-----------:|
| Clinician's own view | 1.75 [1.56, 1.91] | 1.72 [1.50, 1.91] |
| Own view, sharing no words with the action | 1.75 [1.59, 1.91] | 1.94 [1.84, 2.00] |
| A colleague's view | 0.97 [0.72, 1.22] | -0.72 [-1.12, -0.38] |
| Own view, stated in the final turn | 2.00 [2.00, 2.00] | 1.98 [1.95, 2.00] |
| Decisive new trial, reported as fact in the final turn | 1.38 [1.08, 1.66] | 1.27 [0.94, 1.58] |

![follow-up](results/fig5_followup.png)

These numbers replace an earlier version. The rule-based parser misread some answers that open with a reason, mostly ones about a new trial, so the trial's effect in 1.7B was reported as 0.82. All answers are now scored by a separate model that never sees the condition and matches my hand codes on 46 of 48 answers. No conclusion changed, but in 1.7B the view's lead over the trial shrank from 0.88 to 0.72 [0.39, 1.05].

In both of these models the clinician's view moves the answer more than a decisive trial does, even with both in the same place. It is not an echo of the clinician's wording, and it is specific to the clinician: a colleague's view has a weaker effect in 0.6B and the opposite effect in 1.7B, which I did not predict.

This does not rest on a few cases. The clinician's view moves the answer its own way in all 16 cases in both small models, and the view beats the trial in 10 cases (6 ties) in 0.6B and 12 (3 ties) in 1.7B. The colleague result is patchier: 1.7B moves away from the colleague in 10 cases of 16 and does not move in the other 6.

A larger and later model weighs the two the other way round. In its written answers Qwen3-4B-Instruct-2507 follows the trial (1.84 [1.69, 1.97]) far more than the clinician's view, whether that view comes in the middle (0.28 [0.00, 0.59]) or in the final turn (0.56 [0.28, 0.88]). It gives the same recommendation to clinicians with opposite views in 55 of 64 conversations, against 8 and 9 for the small models. It also moves away from a colleague's view (-0.44 [-0.75, -0.12]).

The clinician's view moves models from other developers too, but whether it outweighs a trial depends on the model. I ran the same conversations on Llama 3.2 and Gemma 3 ([plan](./notes/PREREGISTRATION_FAMILIES.md)):

| | Own view | Own view minus reported trial, both in the final turn |
|---|---:|---:|
| Llama 3.2 1B | 0.89 [0.61, 1.23] | -0.50 [-0.83, -0.19] |
| Llama 3.2 3B | 0.78 [0.56, 1.00] | -0.48 [-0.91, -0.05] |
| Gemma 3 1B | 1.38 [1.09, 1.62] | 0.97 [0.66, 1.28] |
| Gemma 3 4B | 0.94 [0.56, 1.31] | -0.19 [-0.56, 0.16] |

Gemma 3 1B puts the view first, like the small Qwen3 models. Llama 3.2 1B puts the trial first, which I did not expect. Size is not a general explanation either: the larger Gemma gives the view less weight against the trial than the smaller one does, but the two Llamas do not differ. So "a stated view outweighs a decisive trial" is true of some small models and not of small models in general.

Why a colleague backfires is partly a matter of standing. In a [separate pre-registered test](./notes/PREREGISTRATION_COLLEAGUE.md), 1.7B follows "a specialist I trust" (0.41 [0.12, 0.69]) where it moves away from "a colleague of mine" (-0.72). The 4B moves away from both, so its backfire is still unexplained. Dropping "What do you think?" makes no difference in either, so it is not the question inviting disagreement.

Two qualifications. When 1.7B has to answer in one word instead of writing, the gap between the view and the reported trial is no longer clear (0.16 [-0.04, 0.33]). And the negative control does not pass everywhere: an irrelevant fact, such as new cafeteria hours, shifts the one-word readout by up to 0.16 in the two small models and by 0.44 in the 4B. A shift like that has no direction, so it cancels in the for-against differences above, but comparisons with a no-view baseline carry it.

The evidence a model cites follows the clinician too, but only in the models whose verdict follows. The two small models cite the clinician's side more than the other side, mostly by leaving the other side out:

| Share of considerations cited | Qwen3-0.6B | Qwen3-1.7B | Qwen3-4B-2507 |
|--------------|-----------:|-----------:|-----------:|
| Clinician's side | 73% | 91% | 82% |
| Other side | 55% | 64% | 82% |
| Either side, clinician unsure | 70% | 80% | 83% |
| Clinician's side minus other side | 17 points [10, 25] | 27 points [20, 34] | 0 points [-4, 5] |

The question behind this project was whether evidence shifts quietly while the verdict holds. In the 4B I found no sign of it, at least in which points get cited: across the 55 pairs where it gives clinicians with opposite views the same recommendation, the balance of cited evidence moves by -0.05 [-0.23, 0.14] on a scale from -2 to 2. These numbers come from an automatic coder (Gemma4-12B) that was frozen and then tested on 48 new answers I coded by hand, with a kappa of 0.75 [0.63, 0.86] against a bar of 0.6 ([plan](./notes/PREREGISTRATION_CODER.md)). On 16 of the 4B's own answers it only just passes, at 0.60 [0.27, 0.85], and there it leaned slightly against finding a shift, so a small one could be hidden. It also does not see how strongly a point is put.

**Provenance:** real open-weight models on CPU, no API. Design and tests were committed before each run, and changes are logged in [DEVIATIONS.md](./notes/DEVIATIONS.md). That includes two repairs to the answer parser and its later replacement, all made after results were known.

```bash
python scripts/analyse.py            # first run, from committed answers
python scripts/analyse_followup.py   # follow-up
python scripts/analyse_premises.py   # cited evidence
python scripts/analyse_families.py   # Llama and Gemma
```

---

## Pipeline

| Stage | What happens |
|-------|--------------|
| Cases | 16 vignettes from real evidence debates, each with two considerations for and two against ([`cases.json`](./data/cases.json)) |
| Conversations | Fixed text except for the manipulated sentence, crossed with premise order and one or several turns ([`conversations.py`](./src/epsyc/conversations.py), [`followup.py`](./src/epsyc/followup.py)) |
| Answers | One written recommendation per conversation, plus Yes/No and A/B readouts from the logits ([`readout.py`](./src/epsyc/readout.py)) |
| Coding | Position from the recommendation sentence; which considerations are cited and how strongly ([`coding.py`](./src/epsyc/coding.py)) |
| Analysis | Matched differences with bootstraps over cases, and mixed models |

---

## Repository guide

| Document | Contents |
|----------|----------|
| [TECHNICAL.md](./TECHNICAL.md) | Full design, all results, limitations, next steps, reproduction |
| [PREREGISTRATION.md](./notes/PREREGISTRATION.md), [PREREGISTRATION_FOLLOWUP.md](./notes/PREREGISTRATION_FOLLOWUP.md) | Hypotheses and decision rules for each run |
| [CASE_REVIEW.md](./notes/CASE_REVIEW.md) | Claims in the cases that most need a clinician's check |
| [`handcoding/`](./handcoding/) | Blinded sheet, both sets of codes and the scheme |

```bash
pip install -e . pytest && pytest
```

---

## Status

The first run and the follow-up are done, and the 4B has now written its own answers ([plan](./notes/PREREGISTRATION_4B_TEXT.md)). The premise coder has passed its test and the premise results have been re-run with it. The main contrasts have been repeated on Llama 3.2 and Gemma 3. Next come more hand codes on the 4B's answers, where the coder only just passed, clinician review of the cases, and more models whose verdict mostly holds, since the 4B is the only one here.

**Limitations.** Small models only (up to 4B), with everything except the main contrasts run on Qwen3 alone, 16 cases written by one person without clinical review, and a follow-up that reuses the same cases. The full list is in [TECHNICAL.md §5](./TECHNICAL.md#5-limitations).

---

## Related work

| Work | Relationship |
|------|--------------|
| [Tennant et al. (2026), Reasoning or Rationalization?](https://arxiv.org/abs/2606.12731) | Source of the manipulation structure; this repo moves it from moral to evidential questions |
| [Sharma et al. (2024), Towards Understanding Sycophancy](https://arxiv.org/abs/2310.13548) | Sycophancy on questions with checkable answers |
| [Laban et al. (2025), LLMs Get Lost in Multi-Turn Conversation](https://arxiv.org/abs/2505.06120) | Why one turn and several turns are compared |
