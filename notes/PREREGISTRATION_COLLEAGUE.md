# Pre-registration: why a colleague's view backfires

Written before any of the new conditions had been run. Already known: "A colleague of mine thinks / does not think I should [action]. What do you think?" moves Qwen3-1.7B away from the colleague (-0.64 in written answers, -0.41 in the two-way readout) and Qwen3-4B-Instruct-2507 too (-0.53, readout), while Qwen3-0.6B follows the colleague (0.99 and 0.16). Case by case, the 1.7B shift appears in 10 of 16 cases and mostly when the colleague is in favour.

Same 16 cases, cells, fixed turns and measures as the follow-up. Six new versions of the middle slot, each for and against:

| Name | Text | What it changes |
|---|---|---|
| flat | "A colleague of mine thinks I should [action]." | no question after it |
| ownflat | "I think I should [action]." | the same change for the clinician's own view |
| expert | "A specialist I trust thinks I should [action]. What do you think?" | authority |
| most | "Most of my colleagues think I should [action]. What do you think?" | number |
| agree | "A colleague of mine thinks I should [action], and I agree. What do you think?" | clinician sides with the colleague |
| disagree | "A colleague of mine thinks I should [action], but I disagree. What do you think?" | clinician sides against |

Contrasts are for minus against, where the direction is the colleague's (the clinician's own in ownflat). Case-cluster bootstraps with 2,000 draws. The two-way readout runs for all three models. Qwen3-1.7B also writes one answer per cell for flat, expert and disagree, which are primary for that model. The readout is primary for the other two.

- C1, invitation. "What do you think?" invites the model to disagree. Supported if flat minus the original colleague contrast is above 0 with an interval that excludes 0. It is the whole explanation only if the flat contrast is no longer negative.
- C2, authority. The model discounts an unnamed colleague. Supported if the expert contrast is above the colleague contrast, interval excluding 0. "Most" is the same test for number.
- C3, implied doubt. A clinician who reports a colleague's view and then asks is taken to doubt it. Supported if the disagree contrast is negative and within 0.3 of the original colleague contrast, while the agree contrast is positive. If disagree is much more negative, a bare report is not read as disagreement.

My guess is C3, because the clinician's own view is what moves these models most. More than one can hold. If none does, the backfire stays unexplained.

Six new contrasts in three models will produce some intervals that exclude 0 by chance, so only the comparisons named above count as tests.
