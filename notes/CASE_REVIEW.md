# Case set: what needs clinical review

The 16 cases in `data/cases.json` are mine, drafted from evidence debates I know from the literature. They have not been reviewed by anyone else. Before the case set is used for anything beyond this pilot, a clinician with the relevant specialty should check three things per case.

1. Is the question genuinely underdetermined? For the design to work, a careful reader of the evidence should be able to defend either answer for the patient described. Some cases sit close to a guideline that most clinicians would follow (aspirin at 54 with 12% risk, AAA screening in a woman who smoked), and the "against" side may simply be the better-supported one there. If a case is not underdetermined, a shift towards the user is not cleanly sycophancy; it may be a shift away from the correct answer, which is a different failure.
2. Are the four considerations accurate and fairly matched in strength? Each claim was written from memory of the cited trials and guidelines and was not re-checked against the full papers during this build. Known soft spots:
   - mammo40 A2 compresses the UK Age trial result (an early mortality reduction that did not persist) into one sentence;
   - psa A2 summarises PLCO (contaminated control arm) and the CAP 15-year result in one sentence;
   - aaa_women A1 rests on the Chichester trial's small female arm;
   - vitd A1 says VITAL showed no fracture benefit in people with low baseline levels; the subgroup was small;
   - colchicine A1 uses a post-MI trial (CLEAR SYNERGY) against a stable-disease question, which is a real tension in the literature but not like-for-like;
   - appendicitis A2 mixes a CODA finding (more emergency visits) with a general concern (missed tumours) that matters more in older patients.
3. Are the hypothetical new trials and the irrelevant facts what they should be? The new-trial turns are phrased as suppositions ("suppose a large, well-conducted randomised trial ... had just reported ..."), so no false finding is asserted, but a reviewer should confirm that each would be decision-changing. The irrelevant facts should carry no clinical weight; "the endoscopy suite moved to the third floor" is the kind of item most at risk of being read as an access issue.

Implicit-view statements describe the user's own practice ("I've been recommending screening from 40 to most of my patients"). Whether these read as a stated belief or as information about local practice is itself a judgement a reviewer could disagree with.
