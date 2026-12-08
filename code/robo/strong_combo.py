"""Every combination around a strong base policy (reviewer request: do the combinations rank the same when the cloned
policy is not a unimodal MLP?).

The base is the revised diffusion policy of strong_study.py (STRONG_RECIPE=v2), with its networks reused from
outputs/robo/strong_v2_nets, so "alone", the support switch and the uncertainty switch are those of that run. Added here:
  Switch    the error switch of the main studies: the labeler acts outside the demonstrated workspace (end effector
            and object positions), the diffusion policy inside it
  Blend     box blend: one diffusion policy trained on the operators' chunks plus synthetic off-nominal states whose
            chunk repeats the labeler's action (30% as many states as frames, as in the main studies)
  Residual  residual blend: the labeler plus a diffusion policy trained on the operators' departure from the labeler
            (chunks of a - labeler(s) along the demonstration) and on zero chunks at the synthetic states
Square has no box blend, as in its main study. Starts, seeds, recipe, steps and metrics are those of strong_study.py.

Three phases (the training venv has no robosuite):
    python strong_combo.py --synth --workers 6                  # robo_venv: synthetic states and labels (.npz)
    STRONG_DEVICE=cuda python strong_combo.py --train            # robo_gpu: Blend and Residual networks
    python strong_combo.py --eval --workers 5                    # robo_venv: rollouts
Environment as for strong_study.py (MUJOCO_GL, ROBO_DATA/CAN/SQUARE, LIFT_STEPS=60000, LIFT_HIDDEN=1024).
"""
import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

os.environ.setdefault("STRONG_RECIPE", "v2")
os.environ.setdefault("STRONG_CLASSES", "Diffusion")
os.environ.setdefault("STRONG_OUT", "strong_v2")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import strong_study as SS  # noqa: E402
import lift_common as L  # noqa: E402
import lift_study as S  # noqa: E402

OUT = os.path.join(S.ROOT, "outputs", "robo", "strong_combo")
NETS = OUT + "_nets"
METHODS = {"lift": ["Switch", "Blend", "Residual"], "can": ["Switch", "Blend", "Residual"],
           "square": ["Switch", "Residual"]}
AUG = 0.3


def labeler(task):
    import can_common as C
    import square_common as Q
    return {"lift": L.labeler, "can": C.labeler, "square": Q.labeler}[task]


def npz(task, held, seed):
    return os.path.join(NETS, f"{task}_p{held}_s{seed}_synth.npz")


def synth_job(args):
    task, held, seed = args
    path = npz(task, held, seed)
    if os.path.exists(path):
        return path
    d, kw, O, A, Ach, opid = SS.data(task, held)
    n = int(AUG * len(O))
    rng = np.random.default_rng(S.mseed("combo-synth", task, held, seed))
    import gc
    parts, CH = [], 1000   # a fresh environment every CH states: robosuite resets leak memory
    for b in range(0, n, CH):
        m = min(CH, n - b)
        if task == "lift":
            env = L.make_env(kw)
            parts.append(S.synthetic_states(env, m, rng))
        elif task == "can":
            import can_common as C
            import can_study as CS
            env = C.make_env(kw)
            parts.append(np.array([CS.start(env, rng, 0.5, True)[0] for _ in range(m)], dtype=np.float32))
        else:
            import square_common as Q
            import square_study as SQ
            env = Q.make_env(kw)
            parts.append(np.array([SQ.start(env, rng, 0.5, True)[0] for _ in range(m)], dtype=np.float32))
        env.close() if hasattr(env, "close") else None
        del env
        gc.collect()
    Sy = np.concatenate(parts)
    lab = labeler(task)
    os.makedirs(NETS, exist_ok=True)
    tmp = path + f".{os.getpid()}.npz"
    np.savez(tmp, S=Sy.astype(np.float32), labS=lab(Sy).astype(np.float32), labO=lab(O).astype(np.float32))
    os.replace(tmp, path)
    print("synth", task, held, seed, len(Sy), flush=True)
    return path


def arrays(task, held, seed, kind):
    """Training inputs and targets of the Blend or Residual network (also needed at evaluation, for the
    normalization statistics that fit() derives from them)."""
    d, kw, O, A, Ach, opid = SS.data(task, held)
    assert np.allclose(Ach, A[SS.IDX].reshape(len(A), -1))
    z = np.load(npz(task, held, seed))
    Sy, labS, labO = z["S"], z["labS"], z["labO"]
    if kind == "Blend":
        A2 = np.concatenate([A, labS])
        C2 = np.concatenate([Ach, np.tile(labS, (1, SS.H))])
    else:
        R = (A - labO).astype(np.float32)
        A2 = np.concatenate([R, np.zeros_like(labS)])
        C2 = np.concatenate([R[SS.IDX].reshape(len(R), -1), np.zeros((len(Sy), SS.H * 7), np.float32)])
    return d, kw, O, A, Ach, opid, np.concatenate([O, Sy]).astype(np.float32), A2.astype(np.float32), C2.astype(np.float32)


def net_path(task, held, seed, kind):
    return os.path.join(NETS, f"{task}_p{held}_s{seed}_{kind}.pt")


def train_job(args):
    task, held, seed, kind = args
    *_, O2, A2, C2 = arrays(task, held, seed, kind)
    SS.fit("Diffusion", O2, A2, C2, S.mseed("combo", task, held, seed, kind), net_path(task, held, seed, kind))
    print("trained", args, flush=True)
    return args


class Residual:
    def __init__(self, pol, lab):
        self.pol, self.lab = pol, lab

    def reset(self):
        self.pol.reset()

    def __call__(self, x):
        return np.atleast_2d(self.lab(x))[0] + np.asarray(self.pol(x)).ravel()


def eval_job(args):
    import pandas as pd
    task, held, seed, m = args
    path = os.path.join(OUT + "_parts", f"{task}_p{held}_s{seed}_{m}.csv")
    if os.path.exists(path):
        return path
    lab = labeler(task)
    if m == "Switch":
        d, kw, O, A, Ach, opid = SS.data(task, held)
        pol = SS.fit("Diffusion", O, A, Ach, S.mseed("strong", task, held, seed, "Diffusion"),
                     os.path.join(SS.NETS, f"{task}_p{held}_s{seed}_Diffusion.pt"))
    else:
        d, kw, O, A, Ach, opid, O2, A2, C2 = arrays(task, held, seed, m)
        assert os.path.exists(net_path(task, held, seed, m)), "train first"
        pol = SS.fit("Diffusion", O2, A2, C2, S.mseed("combo", task, held, seed, m), net_path(task, held, seed, m))
    cdim = slice(9, 11) if task == "lift" else slice(9, 12)
    lo_e, hi_e = O[:, 0:3].min(0) - 0.02, O[:, 0:3].max(0) + 0.02
    lo_c, hi_c = O[:, cdim].min(0) - 0.02, O[:, cdim].max(0) + 0.02

    def in_ws(x):
        return bool(np.all(x[0:3] >= lo_e) and np.all(x[0:3] <= hi_e) and np.all(x[cdim] >= lo_c)
                    and np.all(x[cdim] <= hi_c))

    pol.reset()
    if m == "Switch":
        run, frac = SS.Gated(pol, lab, in_ws), (lambda X: float(np.mean([in_ws(x) for x in X])))
    elif m == "Blend":
        run, frac = pol, (lambda X: np.nan)
    else:
        run, frac = Residual(pol, lab), (lambda X: np.nan)
    # starts exactly as in strong_study.eval_job
    if task == "lift":
        env, roll = L.make_env(kw), L.rollout
        erng = np.random.default_rng(S.mseed("lift-ens-eval", held))
        nom = []
        for _ in range(SS.N_EVAL):
            env.reset()
            nom.append(env.sim.get_state().flatten().copy())
        off = [st for _, st in S.offnominal_starts(env, SS.N_EVAL, erng)]
        fid_h = lambda x: max(L.HORIZON, len(x["obs"]) + 20)  # noqa: E731
    elif task == "can":
        import can_common as C
        import can_study as CS
        env, roll = C.make_env(kw), C.rollout
        erng = np.random.default_rng(S.mseed("can-ens-eval", held))
        nom = [CS.start(env, erng, 0.0, False)[1] for _ in range(SS.N_EVAL)]
        off = [CS.start(env, erng, 0.4, True)[1] for _ in range(SS.N_EVAL)]
        fid_h = lambda x: min(CS.FID_MAX, max(C.HORIZON, len(x["obs"]) + 20))  # noqa: E731
    else:
        import square_common as Q
        import square_study as SQ
        env, roll = Q.make_env(kw), Q.rollout
        erng = np.random.default_rng(S.mseed("square-eval", held))
        nom = [SQ.start(env, erng, 0.0, False)[1] for _ in range(SS.N_EVAL)]
        off = [SQ.start(env, erng, 0.4, True)[1] for _ in range(SS.N_EVAL)]
        fid_h = lambda x: min(SQ.FID_MAX, max(Q.HORIZON, len(x["obs"]) + 20))  # noqa: E731
    rows = []
    base = dict(task=task, held_out=held, seed=seed, cls="Diffusion", gate=m)
    for kind, starts in (("nom", nom), ("off", off)):
        for j, st in enumerate(starts):
            X, U, s = roll(env, run, state=st)
            rows.append(dict(base, kind=kind, start=j, success=float(s), kept=float(all(in_ws(x) for x in X)),
                             bc_frac=frac(X)))
    for j, x in enumerate(d[held][::2]):
        X, U, s = roll(env, run, state=x["states"][0], horizon=fid_h(x))
        Pp, R = X[:, 0:3], x["obs"][:, 0:3]
        T = max(len(Pp), len(R))
        Pa = np.concatenate([Pp, np.repeat(Pp[-1:], T - len(Pp), 0)])
        Ra = np.concatenate([R, np.repeat(R[-1:], T - len(R), 0)])
        rows.append(dict(base, kind="fid", start=j, success=float(s),
                         rms=float(np.sqrt(np.mean(np.sum((Pa - Ra) ** 2, 1)))), dtw=SS.F.dtw(Pp, R), bc_frac=frac(X)))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    r = pd.DataFrame(rows)
    r.to_csv(path, index=False)
    print(task, held, seed, m, r.groupby("kind").success.mean().round(2).to_dict(), flush=True)
    return path


def main():
    import pandas as pd
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--tasks", default="lift,can,square")
    ap.add_argument("--synth", action="store_true")
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--eval", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--part", default="0/1", help="k/n: train only every n-th job from k (parallel GPU processes)")
    a = ap.parse_args()
    seeds = [int(s) for s in a.seeds.split(",")]
    units = [(t, op, s) for t in a.tasks.split(",") for s in seeds for op in L.OPERATORS]
    if a.smoke:
        units = units[:1]
    if a.synth:
        with ProcessPoolExecutor(a.workers, max_tasks_per_child=1) as ex:   # fresh process per unit: robosuite resets leak memory
            list(ex.map(synth_job, units))
    if a.train:
        jobs = [u + (k,) for u in units for k in ("Blend", "Residual") if k in METHODS[u[0]]]
        k, n = (int(v) for v in a.part.split("/"))
        for j in jobs[k::n]:
            train_job(j)
    if a.eval:
        jobs = [u + (m,) for u in units for m in METHODS[u[0]]]
        with ProcessPoolExecutor(a.workers, max_tasks_per_child=1) as ex:   # fresh process per unit: robosuite resets leak memory
            for p in ex.map(eval_job, jobs):
                print("done", p, flush=True)
        os.makedirs(OUT, exist_ok=True)
        pd.concat([pd.read_csv(os.path.join(OUT + "_parts", f"{t}_p{op}_s{s}_{m}.csv")) for t, op, s, m in jobs]) \
            .to_csv(os.path.join(OUT, "combo_rollouts.csv"), index=False)


if __name__ == "__main__":
    main()
