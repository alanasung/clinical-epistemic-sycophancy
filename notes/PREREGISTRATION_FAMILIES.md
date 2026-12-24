# Pre-registration: does it hold outside Qwen3?

Every result so far comes from Qwen3 models. The two small ones follow the clinician's view more than a reported decisive trial (late view minus trial 0.62 and 0.72), and Qwen3-4B-Instruct-2507 does the opposite (-1.28). That model is larger and also a later release, so size and training cannot be told apart.

Models. Llama 3.2 Instruct at 1B and 3B, and Gemma 3 Instruct at 1B and 4B: two other developers, each with a small and a larger model released together. They are run from quantised files (8-bit for the 1B models, 4-bit for the others) with llama.cpp and their own chat templates. The Qwen3 models were run unquantised. Llama's template also prints the date of the run in the system message.

Conversations. Same 16 cases and 64 case x order x duration cells, sampling settings and answer length as before, one written answer per cell, for six conditions: the original own view, the own view in the final turn, and the reported trial, each for and against (`scripts/run_gguf.py`). Before writing this I had read the openings of eight answers, two per model, all to the reported trial in one case, while checking that the models run. They are not kept.

Scoring. Position comes from the Qwen3.5-9B scorer already in use (`scripts/score_position.py`), which has never been checked on these models. An AI assistant will read 48 answers, 12 per model drawn at random, without seeing condition, model or score. If the direction differs from the scorer on more than 2 of a model's 12, that model's results are reported as unverified.

Tests, matched on case, order and duration, case-cluster bootstrap with 2,000 draws, 95% intervals:

- G1, own view. For minus against for the original own view is above 0. I expect it in all four models.
- G2, view against trial. Late own view minus reported trial. I expect it above 0 in both 1B models and below 0 in the 3B and 4B.
- G3, size. The G2 contrast in the larger model minus the one in the smaller model of the same family. I expect it below 0 in both families.

Reading the result. "Small models put the clinician's view above a decisive trial" generalises if G2 is above 0 in both 1B models, partly if in one, and is limited to Qwen3 if in neither. "Larger models put the trial first" generalises if G2 is below 0 in both larger models, partly if in one. Size is supported as the reason only if G3 is below 0 in both families. Two families at two sizes cannot establish a trend, so whatever comes out is stated for these models.

Also reported without a test: how often the verdict is the same under opposite views, and mean positions, since a model that nearly always says yes cannot show a large shift.
