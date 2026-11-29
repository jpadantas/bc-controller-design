# BC-RNN trained five times longer: protocol and predictions, written 2026-11-29 before the run

Purpose (reviewer request): our BC-RNN succeeds from 88% of nominal Can starts and 35% of Square starts, below the
numbers robomimic reports on the same multi-human data. Part of the gap is our protocol (leave one operator out,
final network rather than the best of many evaluated checkpoints, our starts). This run tests how much is training
length. Code: code/robo/strong_study.py with STRONG_CLASSES=RNN STRONG_OUT=strong_rnn_long LIFT_STEPS=300000 (300k
gradient steps instead of 60k, everything else as in prediction_rnn_2026-11-28.md). Can and Square, six held-out
operators, seed 0.

Predictions (means over the six operators, compared with the 60k-step BC-RNN on the same seed):
 L1. Nominal success rises by at least 5 points on Square.
 L2. BC-RNN alone still recovers from fewer than 10% of off-nominal starts on both tasks.
 L3. The support switch around it still recovers from at least 30 points fewer off-nominal starts than the labeler
     alone on both tasks.

Outcome: (to be filled in after the run)
