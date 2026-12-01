"""The environments at a glance (paper Figure 1 and README): three controlled domains and four human-demonstrator
settings. Renders robomimic Lift, Can and Square and Gymnasium Reacher, draws the quadrotor's closed-loop paths and the
pendulum, and reads the FlightGear screenshot from docs/f16.png if present.

    python make_envs_figure.py --render     # robomimic renders, needs robosuite (robo_venv) -> docs/env_*.png
    python make_envs_figure.py              # assemble paper/figures/fig_envs.pdf and docs/environments.png
"""
import argparse
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DOCS = os.path.join(ROOT, "docs")


def render_robomimic():
    import robosuite as suite
    from PIL import Image
    for name, env_name in [("lift", "Lift"), ("can", "PickPlaceCan"), ("square", "NutAssemblySquare")]:
        env = suite.make(env_name, robots="Panda", has_renderer=False, has_offscreen_renderer=True,
                         use_camera_obs=False, ignore_done=True)
        env.reset()
        big = env.sim.render(width=600, height=600, camera_name="frontview")[::-1]
        Image.fromarray(np.ascontiguousarray(big[60:480, 90:510])).resize((360, 360)).save(
            os.path.join(DOCS, f"env_{name}.png"))
        env.close()


def render_gym():
    import gymnasium as gym
    from PIL import Image
    e = gym.make("Reacher-v5", render_mode="rgb_array", width=600, height=600)
    e.reset(seed=3)
    img = e.render()
    Image.fromarray(img[110:490, 110:490]).resize((360, 360)).save(os.path.join(DOCS, "env_reacher.png"))


def quad_paths(ax):
    sys.path.insert(0, os.path.join(ROOT, "code", "v3"))
    import domains as Dm
    D = Dm.Quad3D()
    rng = np.random.default_rng(0)

    def roll(pol, x):
        P = []
        for _ in range(D.horizon):
            P.append(x[:, 0:3].copy())
            x = D.step(x, np.clip(pol(D.obs(x)), -1, 1))
        return np.stack(P)
    demo = roll(D.demonstrator, D.nominal_starts(4, rng))
    rec = roll(D.labeler, D.probe(7.0, 3, rng))
    for i in range(rec.shape[1]):
        ax.plot(*rec[:, i].T, color="#e07814", lw=1.2)
        ax.scatter(*rec[0, i], color="#e07814", s=8)
    for i in range(demo.shape[1]):
        ax.plot(*demo[:, i].T, color="#2870c8", lw=1.2)
    ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
    ax.set_box_aspect((1, 1, 0.8))


def pendulum(ax):
    th = np.radians(150)
    ax.plot([0, np.sin(th)], [0, np.cos(th)], color="#444", lw=4, solid_capstyle="round")
    ax.add_patch(__import__("matplotlib").patches.Circle((np.sin(th), np.cos(th)), 0.12, color="#2870c8"))
    ax.add_patch(__import__("matplotlib").patches.Circle((0, 0), 0.05, color="#222"))
    a = np.linspace(np.radians(5) - 0.5, np.radians(5) + 0.5, 30)
    ax.plot(1.15 * np.sin(a), 1.15 * np.cos(a), color="#2870c8", lw=1, ls="--")
    ax.set_xlim(-1.3, 1.3); ax.set_ylim(-1.3, 1.3); ax.set_aspect("equal"); ax.axis("off")


def assemble():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image
    names = [("Quadrotor", None), ("Reacher", "env_reacher.png"), ("Pendulum", None), ("Lift", "env_lift.png"),
             ("Can", "env_can.png"), ("Square", "env_square.png"), ("F-16 (FlightGear)", "f16.png")]
    fig = plt.figure(figsize=(7.0, 1.25))
    w = 1.0 / len(names)
    for k, (title, f) in enumerate(names):
        if title == "Quadrotor":
            ax = fig.add_axes([k * w, 0.0, w, 0.76], projection="3d")
            quad_paths(ax)
        else:
            ax = fig.add_axes([k * w + 0.004, 0.02, w - 0.008, 0.72])
            if title == "Pendulum":
                pendulum(ax)
            elif os.path.exists(os.path.join(DOCS, f)):
                im = Image.open(os.path.join(DOCS, f)).convert("RGB")
                s = min(im.size)
                im = im.crop(((im.width - s) // 2, (im.height - s) // 2, (im.width + s) // 2, (im.height + s) // 2))
                ax.imshow(im); ax.axis("off")
            else:
                ax.text(0.5, 0.5, "screenshot\npending", ha="center", va="center", fontsize=7); ax.axis("off")
        fig.text(k * w + w / 2, 0.77, title, ha="center", fontsize=7.5)
    fig.text(3 * w / 2, 0.90, "scripted demonstrators", ha="center", fontsize=7, color="#555")
    fig.text(3 * w + 4 * w / 2, 0.90, "human demonstrators", ha="center", fontsize=7, color="#555")
    fig.add_artist(matplotlib.lines.Line2D([3 * w, 3 * w], [0.03, 0.97], color="#999", lw=0.6))
    fig.savefig(os.path.join(ROOT, "paper", "figures", "fig_envs.pdf"), dpi=300)
    fig.savefig(os.path.join(DOCS, "environments.png"), dpi=200)
    print("saved")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--render", action="store_true")
    a = ap.parse_args()
    os.makedirs(DOCS, exist_ok=True)
    if a.render:
        render_robomimic()
    else:
        if not os.path.exists(os.path.join(DOCS, "env_reacher.png")):
            render_gym()
        assemble()
