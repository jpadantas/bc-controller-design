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

Outcome: (to be filled in after the run)
