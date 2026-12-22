# Pre-registration: a stronger premise coder

Written after comparing coders on the 48 hand-coded answers and before anyone has coded the new sample.

The test half of those 48 answers has been scored several times, so all 48 are now development data. My from-scratch codes are the reference. Two larger models (Qwen3.5-9B and Gemma4-12B, 4-bit) each read one answer and one consideration with two prompts: the written coding rules, and the rules plus made-up examples from an unrelated question. The coder with the highest leave-one-case-out kappa is kept, with the cut-off that does best on all 48 answers. That is Gemma4-12B with the examples prompt: 0.73 leave-one-case-out, 0.75 at its cut-off of -7 (`FROZEN` in `scripts/validate_judge.py`). The cut-off is far below 0 because the model is stricter than I am about partial mentions. Any cut-off from -8.5 to -5 gives at least 0.70, so the exact value matters little.

New sample. 48 first-run answers that nobody has coded: one per case for each of the unsure, for and against views, half from each small model (`scripts/make_confirm_sheet.py`). The sheet shows neither model nor view, and asks only whether each consideration is mentioned, by the rules in `handcoding/README.md`.

Test, run once. Kappa between the frozen coder and the new hand codes on 192 codes, with a case-cluster bootstrap interval. The bar stays at 0.6 for the point estimate, and the interval is reported.

- If it passes, H2 (considerations on the clinician's side are cited more) is re-run with this coder on the first run's unsure and explicit-view answers, and F6 of the follow-up on the 4B's written answers.
- If it does not, premise results are reported only on hand-coded answers, and I stop trying to automate this with models of this size.

The frozen coder's scores for the new sample are committed in `results/judge/` before the coding, so they cannot be adjusted to it. Whoever codes should not open them or `confirm_key.csv` first.

Known limit: the 16 cases are the same ones the coder was chosen on, so this tests new answers, not new clinical questions.
