"""Scores the backup filter with a robustness margin (run_margin.py) against the backup filter, and predictions M1-M4
(paper/notes/prediction_margin_2026-12-03.md). Per plant: recovery and retention in the worst of the eight development
settings (means over 15 seeds per setting), and the mean distance to the demonstrator from the common starts (nominal
plant). Writes paper/tables/margin.tex.

    python margin_table.py
"""
import glob
import os

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
V3 = os.path.join(ROOT, "outputs", "v3")
DEV = [("quad3d", 3), ("quad3d", 5), ("quad3d", 10), ("quad3d", 30), ("reacher", 3), ("reacher", 10),
       ("reacher", 30), ("pendulum", 30)]
BS = "\\"


def files(cond, method):
    if cond == "nominal":
        if method == "Backup":
            return [os.path.join(V3, d, f"eps{e}", f"seed{s}.csv") for d, e in DEV for s in range(15)]
        return glob.glob(os.path.join(V3, "only_Backup-margin", "*", "eps*", "seed*.csv"))
    pat = "only_Backup-margin" if method == "Backup-margin" else "only_BC_*"
    return glob.glob(os.path.join(V3, f"noise_{cond}", pat, "*", "eps*", "seed*.csv"))


def rows():
    out = []
    for cond in ("nominal", "noise", "mismatch"):
        for meth in ("Backup", "Backup-margin"):
            for f in files(cond, meth):
                d = pd.read_csv(f)
                st = (d.domain.iloc[0], int(d.demo_eps.iloc[0]))
                if st not in DEV:
                    continue
                d = d[d.method == meth]
                out.append(dict(cond=cond, setting=st, method=meth, rec=d[d.radius > 0].success.mean(),
                                ret=d.kept_inner.iloc[0], dist=d.fid_common.iloc[0]))
    return pd.DataFrame(out)


def main():
    r = rows()
    print(r.groupby(["cond", "method"]).size().to_string())
    per = r.groupby(["cond", "method", "setting"])[["rec", "ret", "dist"]].mean()
    worst = per.groupby(["cond", "method"])[["rec", "ret"]].min()
    pd.set_option("display.width", 200)
    print(per.unstack("method").round(3).to_string())
    print(worst.round(3).to_string())
    nm = per.loc["nominal"]
    m = nm.xs("Backup-margin", level="method")
    b = nm.xs("Backup", level="method")
    print("M1 nominal worst rec/ret:", round(m.rec.min(), 3), round(m.ret.min(), 3))
    print("M2 noise worst ret:", round(worst.loc[("noise", "Backup-margin"), "ret"], 3))
    print("M3 mismatch worst rec, margin vs backup:", round(worst.loc[("mismatch", "Backup-margin"), "rec"], 3),
          round(worst.loc[("mismatch", "Backup"), "rec"], 3))
    print("M4 settings where margin is farther:", int((m.dist > b.dist).sum()), "of", len(m))
    lines = [BS + "begin{tabular}{lcccccc}", BS + "toprule",
             "& " + " & ".join(BS + "multicolumn{2}{c}{" + c + "}" for c in ("Nominal plant", "Noise", "Mismatch"))
             + " " + BS + BS, "& Rec. & Ret. & Rec. & Ret. & Rec. & Ret. " + BS + BS, BS + "midrule"]
    for meth, name in (("Backup", "Backup filter"), ("Backup-margin", "Backup filter, margin")):
        cells = []
        for c in ("nominal", "noise", "mismatch"):
            w = worst.loc[(c, meth)]
            cells += [f"{100 * w.rec:.0f}", f"{100 * w.ret:.0f}"]
        lines.append(f"{name} & " + " & ".join(cells) + " " + BS + BS)
    lines += [BS + "bottomrule", BS + "end{tabular}"]
    open(os.path.join(ROOT, "paper", "tables", "margin.tex"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
