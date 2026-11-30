# Checkpoint averaging: plan

Written on 2026-12-01, after the other results and before the run described here. It is a post-hoc
addition and belongs to none of the questions in `research_questions.md`.

- **A separate run.** The teacher's run kept only its best and last checkpoints, so it cannot be
  averaged. The teacher's configuration (`unigram_8000`, dropout 0.3, seed 1, 50,000 updates) is
  trained again into a new directory, saving the weights every 1,000 updates. GPU training is not
  bitwise reproducible, so this run differs from the teacher's. The teacher and every result
  based on it stay as they are.
- **Candidates:** the average of the last 3, 5 and 10 saved checkpoints, all ending at the final
  update. They are compared with the final checkpoint of the same run.
- **Choice:** each candidate and the final checkpoint get their own length penalty on the
  validation set (the extended grid, by chrF++). The number of checkpoints is the one with the
  highest validation chrF++; ties go to the smaller number.
- **Test:** only the final checkpoint and the chosen average translate the test set, once each.
- **Report:** BLEU and chrF++ on validation and test for both, with the paired bootstrap on each
  split, whatever the outcome, including no gain. The best checkpoint by greedy BLEU, which the
  study uses elsewhere, is reported on validation for context.
