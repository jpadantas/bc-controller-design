# Every combination around the revised diffusion policy: predictions, written 2026-12-03 before the run

Purpose (reviewer request): the human-data studies compare the combinations around an MLP, which is weaker than published
robomimic baselines. Do they rank the same when the cloned policy is strong? The revised diffusion policy
(prediction_strong_v2_2026-11-27.md) succeeds from 98%, 96% and 70% of nominal Lift, Can and Square starts.

Run (code/robo/strong_combo.py): around the revised diffusion policy of strong_v2 (its networks reused), add
  - the error switch (labeler outside the demonstrated workspace), no training;
  - the box blend, a diffusion policy trained on the operators' chunks plus synthetic off-nominal states whose chunk
    repeats the labeler's action (Lift and Can, as in the main studies);
  - the residual blend, the labeler plus a diffusion policy trained on chunks of (operator action - labeler action)
    along the demonstrations and on zero chunks at the synthetic states (all three tasks).
Same recipe, steps, operators, starts and metrics as strong_v2; seeds 0, 1, 2. The networks are trained on the GPU.
Reference values below are the strong_v2 run on the same seeds 0-2 and the labeler alone of the main studies.

Predictions (means over the six held-out operators, each the mean over seeds 0-2):
 B1. On each task the error switch recovers from no more off-nominal starts than the support switch around the same
     policy, plus 5 points (support switch: Lift 89%, Can 63%, Square 30% in the table, recomputed on seeds 0-2).
 B2. On Can and Square the residual blend recovers from at least 20 points fewer off-nominal starts than the labeler
     alone (92% and 87%).
 B3. On Lift and Can the box blend recovers from more off-nominal starts than the MLP box blend (8% and 12%) but from
     fewer than the support switch around the diffusion policy.
 B4. On no task is a learned blend more than 0.5 cm closer to the held-out operator's timed path (Path, all rollouts
     from the operator's starts) than the support switch around the diffusion policy.

Outcome (2026-12-07, code/robo/strong_table.py on seeds 0-2): B1 and B4 held, B2 and B3 failed in part.
Evaluation bug, fixed before scoring: the first evaluation of the residual blend added only the first component of the
labeler's action (the labelers return a 7-vector for a single observation, and the wrapper indexed it again), so every
residual rollout failed. The trained networks were unaffected. The wrapper was fixed (strong_combo.Residual) and the
54 residual units were rerun with the same networks, seeds and starts. The buggy results are kept in
outputs/robo/strong_combo_parts_buggy_residual.
 B1 held. Error switch vs support switch recovery: Lift 78 vs 89, Can 53 vs 61, Square 6 vs 30.
 B2 failed in part. Residual blend recovery: Can 77 (labeler 92, only 15 points fewer), Square 38 (87).
 B3 failed in part. Box blend recovery: Lift 60 (MLP box blend 8, support switch 89), held. Can 66, above the support
    switch's 61 (4 of 6 operators), failed.
 B4 held. Path, support switch minus blend: Lift -0.2 (box) and -0.7 (residual) cm, Can -0.6 and -0.4, Square -4.6.
So around a strong cloned policy the learned blends recover more than around the MLP and, on Can, more than the support
switch (residual blend 77%), at the support switch's distance from the operator, but still below the labeler alone and
the MLP ensemble switch (87%), and with lower nominal success (residual blend 86% on Lift, 53% on Square).
