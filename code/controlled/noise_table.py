"""Table of the imperfect-plant runs (run_noise.py -> paper/tables/noise.tex).

For each method and plant (nominal, noise, mismatch): recovery and retention in the worst of the five settings
(the lowest per-setting mean over 15 seeds) of the eight development settings, and the mean over settings.
Also scores predictions N1-N4 (paper/notes/prediction_noise15_2026-12-02.md) on the units new in the 15-seed run.

    python noise_table.py
"""
import glob
import os

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SETTINGS = [("quad3d", 3), ("quad3d", 5), ("quad3d", 10), ("quad3d", 30), ("reacher", 3), ("reacher", 10),
            ("reacher", 30), ("pendulum", 30)]
OLD = [("quad3d", 3), ("quad3d", 10), ("reacher", 3), ("reacher", 10), ("pendulum", 30)]
SEEDS = range(15)
ROWS = [("Switch", "Error switch"), ("Simplex", "Simplex"), ("Switch-support", "Support switch"),
        ("Filter", "Look-ahead switch"), ("Backup", "Backup filter"), ("Backup-margin", "Backup filter, margin"), ("Blend-box", "Box blend"),
        ("DAgger-L", "DAgger-L"), ("Residual-box", "Residual blend"), ("Labeler", "Labeler alone")]
BS = "\\"


def rows():
    out = []
    for cond in ("nominal", "noise", "mismatch"):
        if cond == "nominal":
            files = [os.path.join(ROOT, "outputs", "v3", d, f"eps{e}", f"seed{s}.csv") for d, e in SETTINGS
                     for s in SEEDS]
            files += glob.glob(os.path.join(ROOT, "outputs", "v3", "only_Backup-margin", "*", "eps*", "seed*.csv"))
        else:
            files = glob.glob(os.path.join(ROOT, "outputs", "v3", f"noise_{cond}", "only_*", "*", "eps*", "seed*.csv"))
        for f in files:
            d = pd.read_csv(f)
            rec = d[d.radius > 0].groupby("method").success.mean()
            one = d.groupby("method").kept_inner.first()
            st = (d.domain.iloc[0], int(d.demo_eps.iloc[0]))
            sd = int(os.path.basename(f)[4:-4])
            if st not in SETTINGS:
                continue
            for m in one.index:
                out.append(dict(cond=cond, setting=st, seed=sd, new=(st not in OLD or sd >= 10), method=m,
                                rec=rec[m], ret=one[m]))
    return pd.DataFrame(out)


def main():
    r = rows()
    per = r.groupby(["cond", "setting", "method"])[["rec", "ret"]].mean()
    worst = per.groupby(["cond", "method"]).min()
    lines = [BS + "begin{tabular}{lcccccc}", BS + "toprule",
             "& " + " & ".join(BS + "multicolumn{2}{c}{" + c + "}" for c in ("Nominal plant", "Noise", "Mismatch"))
             + " " + BS + BS,
             "& Rec. & Ret. & Rec. & Ret. & Rec. & Ret. " + BS + BS, BS + "midrule"]
    for m, name in ROWS:
        cells = []
        for c in ("nominal", "noise", "mismatch"):
            w = worst.loc[(c, m)]
            cells += [f"{100 * w.rec:.0f}", f"{100 * w.ret:.0f}"]
        lines.append(f"{name} & " + " & ".join(cells) + " " + BS + BS)
    lines += [BS + "bottomrule", BS + "end{tabular}"]
    out = os.path.join(ROOT, "paper", "tables", "noise.tex")
    open(out, "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(per.unstack("cond").round(2).to_string())
    n = r[r.new].groupby(["cond", "setting", "method"])[["rec", "ret"]].mean()
    g = lambda c, m: n.loc[c].xs(m, level="method")
    print("N1", {c: (g(c, "Switch-support").rec.min().round(3), g(c, "Switch-support").ret.min().round(3))
                 for c in ("noise", "mismatch")})
    print("N2", {m: g("mismatch", m).rec.min().round(3) for m in ("Filter", "Backup")})
    print("N3", g("noise", "Backup").ret.min().round(3))
    print("N4", g("mismatch", "Labeler").rec.min().round(3))


if __name__ == "__main__":
    main()
