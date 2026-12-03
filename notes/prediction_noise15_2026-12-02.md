# Imperfect plant on all eight development settings with 15 seeds: predictions, written 2026-12-02 before the run

Purpose (reviewer request): the imperfect-plant study (run_noise.py: process plus 2% sensor noise, or actuator gain
0.8 with a one-step delay) carries a recommendation but was exploratory, on five settings and ten seeds. This
extension runs the same code on the eight development settings (quadrotor 3, 5, 10, 30 episodes; Reacher 3, 10, 30;
pendulum 30) with seeds 0-14: `python run_noise.py --dev --workers 16`. Nothing else changes.

The predictions are scored on the new units only, that is the units not in the first run: seeds 10-14 in the five
earlier settings, and seeds 0-14 in quadrotor 5, quadrotor 30 and Reacher 30. Means over seeds per setting.

 N1. Under both noise and mismatch, the support switch recovers from at least 90% of probes and retains at least 90%
     of inner nominal starts in every one of the eight settings.
 N2. Under mismatch, the look-ahead switch and the backup filter each recover from fewer than 50% of probes in at
     least one setting.
 N3. Under noise, the backup filter retains fewer than 50% of inner nominal starts in at least one setting.
 N4. Under mismatch, the labeler alone recovers from at least 90% of probes in every setting.

Outcome (2026-12-02, code/v3/noise_table.py, new units only): all four held.
 N1 held. Support switch, worst setting: noise recovery 96%, retention 99%; mismatch recovery 96%, retention 96%.
 N2 held. Mismatch, worst setting: look-ahead switch 10% recovery, backup filter 7% (both in the pendulum).
 N3 held. Noise, backup filter retention 26% in the worst setting (Reacher, 3 episodes).
 N4 held. Mismatch, labeler alone recovers from at least 96% in every setting.
The paper's table now pools all 15 seeds in all eight settings.
