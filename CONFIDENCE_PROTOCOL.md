# Confidence study protocol (written 2026-12-31, before the locked set is scored)

Question: does a fitted model give LeBot a better chance of winning points than its current buzz rule?

**Names.** The number the language model reports is its *stated confidence*. *Probability* means the output of a fitted model, checked for calibration.

**Primary metric.** Net tossup points per question (ours minus theirs) in the replay of recorded matches against the humans' real buzzes. A buzz is timed when the check it rests on has arrived (sent time plus recorded latency).

**Secondary.** Buzz precision, buzz rate, mean buzz position, wrong interrupts, expected wins (chance no human has buzzed yet, from recorded human buzz times, times right). Brier score and log loss; calibration error second; AUC pooled and by third of the question.

**Splits.** 20% of questions are locked (`confidence_locked.json`, seed 20261231, by source and question type). Everything is chosen on the other 80% with 5-fold cross-validation grouped by question. The 2019 nationals replay is a second unseen test. Both are scored once.

**Fresh held-out set (added before the final scoring).** The remaining ISOBowl and Stanford/JHU/DASONI tossups (`levels/iso-rest.json`, `levels/ssb-rest.json`, 855 eligible tossups with human buzz times, cut in random order so any prefix is an unbiased sample) are partly collected: the run was stopped at 72 questions on 2026-12-31. They have not been seen during any fitting. When complete they are scored once with the model and bar frozen as they stand after this study (fitted on the unlocked 80% of the current sets, fixed seeds), before they are ever added to training. For every tossup with human buzz times, the per-question best buzz point is then computed both ways: the oracle (first moment the guess is right) and the expected-points rule.

**Models.** Stated confidence as is; Platt on stated confidence; the current 19-number model; logistic regression with multiple-choice interactions; boosted trees; neural nets (16) and (32,16). Chosen model: lowest cross-validated log loss. A trees model without any stated-confidence feature measures what the number adds.

**Baseline ladder.** Wait for the whole question; buzz after word k; a threshold on each model; the current player's rule; each model in the player's early-buzz slot; the derived bar; and an oracle that buzzes at the first moment the guess is right (upper bound).

**Threshold rule.** A threshold, word count or bar is the one with the most net points on the training folds (averaged with its neighbours). The derived bar comes from the scoring (+4, or 4 to them for a wrong interrupt), the human buzz times and how the probability moves between tenths of a question.

**Install rule.** Change the test player only if a model in the player beats the current rule on the ten NSBA games with a 95% paired interval (resampling questions) above zero and is not worse on nationals.

**Known leaks, stated once.** Before this protocol, models and neural-net settings were compared by cross-validation on all the data, including what is now locked. The current rule's model (`player_train.npz`) was trained on some locked questions and its rules were tuned by reading mistakes on the ten games. Both favour the current rule or flatter the learned models slightly. The questions of the matches and the 2019 final were public before the language models' training cutoffs.
