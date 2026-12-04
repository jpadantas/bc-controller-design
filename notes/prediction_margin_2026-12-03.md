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

Outcome (2026-12-04, code/v3/margin_table.py; 120 units per plant): two held, two failed.
 M1 held to rounding. Worst nominal recovery 95.7% (Reacher, equal to the labeler alone's and the backup filter's
    95.7%), retention 100% in every setting. Strictly, 95.7 < 96.
 M2 held. Worst retention under noise 99.1% (backup filter 23.0%); worst recovery under noise 95.9% (76%).
 M3 failed. Worst recovery under mismatch 2.3% (backup filter 2.4%), both in the pendulum. Worst retention under
    mismatch rose from 17% to 42% (Reacher, 3 episodes).
 M4 failed. It is farther from the demonstrator than the backup filter in 3 of 8 settings (quadrotor 5, 10, 30
    episodes) and closer in the other five (Reacher 1.7 vs 2.3 cm with 3 episodes).
So the backup filter's failure under noise came from the missing margin, while its failure under mismatch did not.
