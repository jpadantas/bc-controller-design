"""The backup filter with a robustness margin (run.BackupMargin) on the eight development settings, 15 seeds, with the
nominal plant and with the imperfect plants of run_noise.py (reviewer request: the backup filter has no robustness
margin, and its failures under noise may reflect the implementation rather than the family of backup-CBF filters).
Predictions: paper/notes/prediction_margin_2026-12-03.md.

    python run_margin.py --workers 16
Writes outputs/v3/only_Backup-margin/... (nominal) and outputs/v3/noise_<cond>/only_Backup-margin/...
"""
import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor

os.environ["NOISE_METHODS"] = "Backup-margin"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_noise as N  # noqa: E402

ORIG_OUT, ORIG_ROLLOUT = N.R.OUT, N.R.rollout   # run_noise.job changes these module globals


def nominal(args):
    dname, eps, seed = args
    R = N.R
    R.OUT, R.rollout = ORIG_OUT, ORIG_ROLLOUT
    os.environ["ONLY"] = "Backup-margin"
    return R.run_seed((dname, seed, eps))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    units = [(d, e, s) for d, e in N.DEV for s in range(15)]
    with ProcessPoolExecutor(a.workers) as ex:
        futs = [ex.submit(nominal, u) for u in units]
        futs += [ex.submit(N.job, (c, d, e, s)) for c in ("noise", "mismatch") for d, e, s in units]
        for f in futs:
            print(f.result(), flush=True)


if __name__ == "__main__":
    main()
