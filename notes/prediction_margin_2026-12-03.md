# Backup filter with a robustness margin: predictions, written 2026-12-03 before the run

Purpose (reviewer request): the backup filter certifies an action if one step of it followed by 1 s of the labeler stays
inside the nominal set, with the true model and no robustness margin. Under plant noise it keeps only 23% of inner
Reacher starts, and under actuator mismatch it recovers from 2% of pendulum probes (tab:noise). A reviewer argued this
reflects the implementation rather than the family of backup-CBF filters, whose robust forms tighten the constraint.

Method "Backup-margin" (code/v3/run.py, BackupMargin): identical to the backup filter, but the certified trajectory must
stay inside the nominal set shrunk to 75% of its radius (MARGIN = 0.25), with the domain's envelope unchanged. The value
0.25 was fixed before any run. Run: `python run_margin.py --workers 16`, the eight development settings with seeds 0-14,
under the nominal plant and under the noise and mismatch plants of run_noise.py (policies and models trained on the
nominal plant, as before).

Predictions (means over seeds per setting; "worst" = lowest over the eight settings; reference values are the backup
filter's in tab:noise and tab:main):
 M1. Nominal plant: it recovers from at least 96% of probes and retains at least 96% of inner starts in every setting.
 M2. Noise: its worst-setting retention is at least 60% (backup filter 23%).
 M3. Mismatch: its worst-setting recovery is at least 20 points above the backup filter's (2%).
 M4. Nominal plant: it is farther from the demonstrator (mean distance from the common starts) than the backup filter in
     at least six of the eight settings.

Outcome: (to be filled in after the run)
