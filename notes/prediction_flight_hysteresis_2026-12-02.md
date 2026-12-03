# Flight support switch with hysteresis: predictions, written 2026-12-02 before the run

Purpose (reviewer request): the flight support switch hands control back to BC as soon as the input is again
inside the support and within 10,000 ft of the slot. It crashes in 3 of 15 upset probes, like Simplex, where the
blends never do, and its aileron-rate distance to the held-out pilot (33) is two to three times the blends' (10, 14)
and the labeler's (14). A switch with hysteresis is the cheap fix a reader would ask for.

Method "Support-H" (fg_experiment_v4.py): hands over exactly as the support switch does (outside the 95th-percentile
leave-one-pilot-out nearest-neighbor distance, or slot error above 10,000 ft), and returns control to BC only after
the input has been within the 90th-percentile distance and within 8,000 ft of the slot for 20 consecutive steps
(2 s at 10 Hz). Same BC network as the support switch (checked: identical action error on pilot 1, seed 0).
Nothing else changes.

Runs, same starts and seeds as the support switch rows of the main table:

    FG_SEEDS=0,1,2,3,4,5,6,7,8,9 python fg_experiment_v4.py --workers 6 --methods Support-H
    FG_SEEDS=0,1,2 FG_METHODS=Support-H python fg_extra_v4.py --workers 5

Predictions, compared with the support switch row (tab:flight):

 H1. Support-H crashes in at most 1 of the 15 upset probes (support switch 3/15).
 H2. Its aileron-rate distance to the held-out pilot is below 25 (support switch 33).
 H3. Over the five pilots' starts it crashes in at most 1% of rollouts, and its share of time within 5 kft of the
     slot is within 5 points of the support switch's 48%.
 H4. It runs the cloned policy a smaller share of the time than the support switch (86%), and its track distance
     to the held-out pilot stays above the labeler alone's 6.0 kft, so the conclusion that no combination is
     clearly closer to the pilots than the labeler does not change.

Outcome (2026-12-03, fg_flight_table.py with FLIGHT_EXP=experiment_v4; 250 rollouts and 30 probes, all flown):
 H1 held. 0 of 15 upset probes crashed (support switch 3/15), 0 of 15 from 6,000 ft.
 H2 failed. Aileron-rate distance 38 (support switch 33), so the rough aileron is not mainly from switching back and forth.
 H3 failed in part. No crash in 250 rollouts (held), but 56% of the time within 5 kft of the slot, 8 points above the
    support switch's 48% (outside the 5-point band, in the good direction). Slot error at 120 s 3.2 vs 4.5 kft.
 H4 held. BC acts 76% of the time from the pilots' starts (support switch 86%, same counting method, which
    reproduces the paper's 86%), track 6.5 kft against 6.0 for the labeler alone.
