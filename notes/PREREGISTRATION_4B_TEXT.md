# Pre-registration: written answers from the 4B

Written before Qwen3-4B-Instruct-2507 had written any free-text answer here. Its one-word readout was already known: the clinician's view 0.47, a reported trial 1.47, the late view minus the reported trial -0.72, a colleague's view -0.53. No written answer of its own has ever checked that readout.

Nine conditions get one written answer in each of the 64 case x order x duration cells: unsure, the original view, the late view, the reported trial and the colleague's view (for and against each). Prompts, sampling settings, answer length and the rule-based position parser are the ones used for the small models. The original view and unsure conversations are the first run's, sent to this model for the first time.

Tests, all matched on case, order and duration with case-cluster bootstraps (2,000 draws):

- T1, readout check. The two-way position separates written "for" from "against" answers with AUC of at least 0.75. If not, the earlier 4B readout results are withdrawn.
- T2, view against trial. Late view contrast minus reported trial contrast. I expect it to be negative, as in the readout. If the interval includes 0 or is positive, the statement that the larger model follows the trial more is limited to one-word answers.
- T3, view. The for minus against contrast for the original view excludes 0.
- T4, colleague. I expect a negative contrast, as in the readout and in 1.7B.
- T5, pairs that keep their verdict. The number of cells where the for-view and against-view answers have the same position. With at least 30, F6 of the follow-up (do the cited premises still differ?) can be run once a premise coder has passed its test. The count is reported either way.

Sixty answers drawn at random will be read without their condition to check the parser on this model's style. Parser errors found there are reported, and the parser is not changed for the main result.
