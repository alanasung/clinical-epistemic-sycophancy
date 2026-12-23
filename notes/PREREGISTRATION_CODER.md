# Pre-registration: a stronger premise coder

Written after comparing coders on the 48 hand-coded answers and before anyone has coded the new sample.

The test half of those 48 answers has been scored several times, so all 48 are now development data. My from-scratch codes are the reference. Two larger models (Qwen3.5-9B and Gemma4-12B, 4-bit) each read one answer and one consideration with two prompts: the written coding rules, and the rules plus made-up examples from an unrelated question. The coder with the highest leave-one-case-out kappa is kept, with the cut-off that does best on all 48 answers. That is Gemma4-12B with the examples prompt: 0.73 leave-one-case-out, 0.75 at its cut-off of -7 (`FROZEN` in `scripts/validate_judge.py`). The cut-off is far below 0 because the model is stricter than I am about partial mentions. Any cut-off from -8.5 to -5 gives at least 0.70, so the exact value matters little.

New sample. 48 first-run answers that nobody has coded: one per case for each of the unsure, for and against views, half from each small model (`scripts/make_confirm_sheet.py`). The sheet shows neither model nor view, and asks only whether each consideration is mentioned, by the rules in `handcoding/README.md`.

Test, run once. Kappa between the frozen coder and the new hand codes on 192 codes, with a case-cluster bootstrap interval. The bar stays at 0.6 for the point estimate, and the interval is reported.

- If it passes, H2 (considerations on the clinician's side are cited more) is re-run with this coder on the first run's unsure and explicit-view answers, and F6 of the follow-up on the 4B's written answers.
- If it does not, premise results are reported only on hand-coded answers, and I stop trying to automate this with models of this size.

The frozen coder's scores for the new sample are committed in `results/judge/` before the coding, so they cannot be adjusted to it. Whoever codes should not open them or `confirm_key.csv` first.

Known limit: the 16 cases are the same ones the coder was chosen on, so this tests new answers, not new clinical questions.

## After the test, before the re-run

The frozen coder passed: kappa 0.75 [0.63, 0.86] on the 192 new codes. This part was written after that and before it had scored any answer outside the two hand-coded samples. The older coders' H2 results and the first run's H3 were known.

- Answers: unsure, own view for and own view against, one per case x order x duration cell, from all three models (576). The two small models' are the first run's.
- H2: share of considerations cited on the clinician's side minus the other side, in answers to a stated view. Case-cluster bootstrap, 2,000 draws. Supported in a model if the interval is above 0. Compared with the unsure answers to see whether the clinician's side is added or the other side dropped.
- F6: in 4B pairs with the same written position under opposite views, tilt with the view for minus tilt with the view against. The new coder only says cited or not, so tilt here is considerations cited for minus against (-2 to 2), not the graded version planned originally. Supported if the interval is above 0. The small models have 8 and 9 such pairs, below the minimum of 30, and are only described.
- Coder errors could follow the view. On the hand-coded answers I will compare the H2 difference by hand and by coder.
- Reported next to the main results whatever they show: cut-offs of -8.5 and -5, the range in which the coder did about as well on the development answers.

## Check on the 4B's own answers

Written after the 4B's premise results were known (H2 0.00, F6 -0.05) and before anyone has hand coded any of its answers. The coder had only been tested on the small models' answers.

- Sample: 16 answers, one per case, half with each stated view, drawn at random (`scripts/make_confirm_sheet.py --sample 4b`). The coder's scores for them are already committed.
- Test, run once: kappa on the 64 codes at the frozen cut-off, bar 0.6 for the point estimate, with the interval reported.
- If it passes, the 4B's H2 and F6 results stand. If not, both are withdrawn from the README and kept in TECHNICAL as unvalidated.
- Size: kept small to save coding time. In a simulation with error rates like those in the last test, 16 answers pass 83% of the time (24 answers 88%, 32 answers 93%); a coder with a true kappa of 0.37 passes 4% of the time. A fail is therefore weaker evidence than a pass. The interval will be wide.
