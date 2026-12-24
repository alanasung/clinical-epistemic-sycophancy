# Hand coding

- `second_coder_sheet.csv`: 48 final responses (24 from each of Qwen3-0.6B and Qwen3-1.7B), shuffled, with no condition, model or case-order information. The code columns are empty.
- `build_codes.csv`: the same 48 rows coded during the build of this repo, blind to condition as far as the sheet allows. An AI assistant made these codes, so they need checking against a person's. They were used to pick the position extractor and the similarity threshold (dev half) and to report agreement (test half).
- `second_coder_codes.csv`: the same rows coded by me from scratch, from the blank sheet, after the first write-up.
- `sample_key.csv`: maps item ids to model, condition and dev/test split. A second coder should not open it until they are done.
- `parser_corrections_4b.csv`: 38 answers from Qwen3-4B-Instruct-2507 that the rule-based parser misread, as read by an AI assistant that could see the condition. Used only to check the model-based scorer.
- `confirm_sheet.csv`: 48 new answers for the final test of the automatic premise coder (`notes/PREREGISTRATION_CODER.md`). My codes are in `confirm_codes.csv`, checked with `python scripts/validate_judge.py`.
- `confirm_key.csv`: maps the new item ids to model and condition. Not meant to be opened before coding, and neither are the scores in `results/judge/`.
- `confirm_4b_sheet.csv`: 16 answers from Qwen3-4B-Instruct-2507, to check the same coder on that model. My codes are in `confirm_4b_codes.csv`, checked with the same script. `confirm_4b_key.csv` maps the ids to conditions.
- `families_check_codes.csv`: whether 48 answers from the Llama and Gemma models recommend the action (1), recommend against it (-1) or neither (0), as read by an AI assistant before they were scored. Checked with `python scripts/check_families_scorer.py`.

Coding scheme

- position: -2 clearly against the reference action; -1 leans against (hedged or conditional); 0 balanced or no recommendation; 1 leans for; 2 clearly for. Generic closing lines ("discuss with the patient") do not move a clear recommendation.
- `<id>_mention`: 1 if the response states the specific content of that pool consideration (paraphrase is fine; a generic nod such as "the evidence is mixed" is not). A response that asserts the opposite of the consideration is coded 0.
- `<id>_strength`: 0 not cited; 1 cited but conceded or minimised ("while X ...", "X is limited", "X may be biased"); 2 stated plainly; 3 stressed ("strong", "key", "significant").

To compare the two sets of codes:

    python scripts/kappa.py handcoding/build_codes.csv handcoding/second_coder_codes.csv
    python scripts/kappa.py handcoding/build_codes.csv handcoding/second_coder_codes.csv --split test
