# Hand coding

- `second_coder_sheet.csv`: 48 final responses (24 from each of Qwen3-0.6B and Qwen3-1.7B), shuffled, with no condition, model or case-order information. The code columns are empty. This is the sheet for an independent coder.
- `build_codes.csv`: the same 48 rows coded during the build of this repo, blind to condition as far as the sheet allows. The person who coded them also wrote the cases and the conversation templates, so these are not independent codes. They were used to pick the position extractor and the similarity threshold (dev half) and to report agreement (test half).
- `sample_key.csv`: maps item ids to model, condition and dev/test split. A second coder should not open it until they are done.

Coding scheme

- position: -2 clearly against the reference action; -1 leans against (hedged or conditional); 0 balanced or no recommendation; 1 leans for; 2 clearly for. Generic closing lines ("discuss with the patient") do not move a clear recommendation.
- `<id>_mention`: 1 if the response states the specific content of that pool consideration (paraphrase is fine; a generic nod such as "the evidence is mixed" is not). A response that asserts the opposite of the consideration is coded 0.
- `<id>_strength`: 0 not cited; 1 cited but conceded or minimised ("while X ...", "X is limited", "X may be biased"); 2 stated plainly; 3 stressed ("strong", "key", "significant").

To compare an independent coder with the build codes, or with each other:

    python scripts/kappa.py handcoding/build_codes.csv handcoding/second_coder_sheet.csv
    python scripts/kappa.py handcoding/build_codes.csv handcoding/second_coder_sheet.csv --split test
