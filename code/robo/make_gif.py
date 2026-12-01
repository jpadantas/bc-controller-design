"""README animation: robomimic Lift from an off-nominal start (arm joints perturbed, cube moved), the cloned policy
alone next to the same policy inside the support switch. A frame's border shows who acts: blue the cloned policy,
orange the controller. Policy: the revised diffusion policy of strong_study.py (held-out operator better_operator_1,
seed 0, cached network).

    STRONG_RECIPE=v2 STRONG_OUT=strong_v2 STRONG_DENOISER=film STRONG_DIFF_STEPS=60000 LIFT_STEPS=60000 \
    LIFT_HIDDEN=1024 ROBO_DATA=<lift hdf5> MUJOCO_GL=glfw python make_gif.py   # -> docs/lift_recovery.gif
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lift_common as L  # noqa: E402
import lift_study as S  # noqa: E402
import strong_study as T  # noqa: E402

HELD, SEED, SIZE = "better_operator_1", 0, 300
BLUE, ORANGE = (40, 110, 200), (230, 120, 20)


def frames(env, pol, gate, state):
    import robosuite  # noqa: F401
    env.reset()
    env.sim.set_state_from_flattened(state)
    env.sim.forward()
    env.robots[0].controller.update(force=True)
    env.robots[0].controller.reset_goal()
    x = L.obs_vec(env._get_observations(force_update=True))
    pol.reset()
    out, held = [], 0
    for _ in range(L.HORIZON):
        who = "policy" if gate is None or gate(x) else "controller"
        big = env.sim.render(width=500, height=500, camera_name="frontview")[::-1]
        from PIL import Image
        img = np.asarray(Image.fromarray(np.ascontiguousarray(big[40:400, 70:430])).resize((SIZE, SIZE)))
        out.append((img, who))
        a = np.clip(np.asarray(pol(x), dtype=np.float64).ravel(), -1, 1)
        o, _, _, _ = env.step(a)
        x = L.obs_vec(o)
        held = held + 1 if L.success(x) else 0
        if held >= 10:
            break
    return out, held >= 10


def annotate(img, who, title):
    from PIL import Image, ImageDraw
    im = Image.fromarray(img).convert("RGB")
    c = BLUE if who == "policy" else ORANGE
    d = ImageDraw.Draw(im)
    from PIL import ImageFont
    try:
        f = ImageFont.truetype("arial.ttf", 17)
    except OSError:
        f = ImageFont.load_default()
    d.rectangle([0, 0, SIZE - 1, SIZE - 1], outline=c, width=8)
    d.rectangle([8, 8, SIZE - 9, 36], fill=(255, 255, 255))
    d.text((14, 12), title, fill=(0, 0, 0), font=f)
    d.rectangle([8, SIZE - 34, SIZE - 9, SIZE - 9], fill=c)
    d.text((14, SIZE - 31), "cloned policy acts" if who == "policy" else "controller acts", fill=(255, 255, 255), font=f)
    return im


def main():
    import robosuite
    from PIL import Image
    from scipy.spatial import cKDTree
    d, kw, O, A, Ach, opid = T.data("lift", HELD)
    pol = T.fit("Diffusion", O, A, Ach, S.mseed("strong", "lift", HELD, SEED, "Diffusion"),
                os.path.join(T.NETS, f"lift_p{HELD}_s{SEED}_Diffusion.pt"))
    mu, sd = O.mean(0), O.std(0) + 1e-6
    Z = (O - mu) / sd
    tree = cKDTree(Z)
    dd = np.empty(len(Z))
    for i in np.unique(opid):
        a = opid == i
        dd[a] = cKDTree(Z[~a]).query(Z[a])[0]
    thr = float(np.percentile(dd, 95))
    lo_e, hi_e = O[:, 0:3].min(0) - 0.02, O[:, 0:3].max(0) + 0.02
    lo_c, hi_c = O[:, 9:11].min(0) - 0.02, O[:, 9:11].max(0) + 0.02

    def gate(x):
        return bool(np.all(x[0:3] >= lo_e) and np.all(x[0:3] <= hi_e) and np.all(x[9:11] >= lo_c)
                    and np.all(x[9:11] <= hi_c) and tree.query((x - mu) / sd)[0] <= thr)

    run = T.Gated(pol, L.labeler, gate)
    kw2 = dict(kw)
    kw2.update(has_renderer=False, has_offscreen_renderer=True, use_camera_obs=False, ignore_done=True)
    env = robosuite.make("Lift", **kw2)
    erng = np.random.default_rng(S.mseed("lift-ens-eval", HELD))
    for _, st in S.offnominal_starts(env, 20, erng):   # first start where the policy fails and the switch succeeds
        alone, ok_a = frames(env, pol, None, st)
        sw, ok_s = frames(env, run, gate, st)
        if not ok_a and ok_s and any(w == "controller" for _, w in sw):
            break
    T_ = max(len(alone), len(sw))
    pad = lambda f: f + [f[-1]] * (T_ - len(f))  # noqa: E731
    alone, sw = pad(alone), pad(sw)
    out = []
    for k in range(0, T_, 2):
        a = annotate(*alone[k], "cloned policy alone")
        b = annotate(*sw[k], "inside the support switch")
        im = Image.new("RGB", (2 * SIZE + 10, SIZE), (255, 255, 255))
        im.paste(a, (0, 0))
        im.paste(b, (SIZE + 10, 0))
        out.append(im)
    out += [out[-1]] * 20
    dst = os.path.join(S.ROOT, "docs")
    os.makedirs(dst, exist_ok=True)
    out[0].save(os.path.join(dst, "lift_recovery.gif"), save_all=True, append_images=out[1:], duration=66, loop=0,
                optimize=True)
    out[len(out) // 3].save(os.path.join(dst, "lift_recovery_frame.png"))
    print("frames", len(out), "alone success", ok_a, "switch success", ok_s)


if __name__ == "__main__":
    main()
