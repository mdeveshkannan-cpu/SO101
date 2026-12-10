"""Real arm vs sim (before and after fitting), from a sysid_run.py log.

    python real\\compare.py results\\sysid_real_YYYYMMDD_HHMMSS.csv
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "real"))
from fit import read_log, simulate  # noqa: E402
from so101_sim.params import PRESETS  # noqa: E402
from sysid_run import DT, JOINTS  # noqa: E402

PRESET_LABELS = {"menagerie_stock": "stock Menagerie", "default_12v": "published 12 V values", "my_arm": "fitted to your arm"}


def main():
    log = sys.argv[1]
    seg, goal, pos, load = read_log(log)
    seg = np.array(seg)
    out = ROOT / "results"
    rows = []
    sims = {}
    # Held-out check: the unfold move (all joints at once) was NOT used for fitting.
    idx = np.where(seg == "approach")[0]
    for name in PRESET_LABELS:
        p = PRESETS[name]
        q, l = simulate(p, goal[idx], pos[idx[0]])
        sims[name] = (q, l)
        rmse = np.degrees(np.sqrt(np.mean((q[:, :5] - pos[idx, :5]) ** 2, axis=0)))
        rows.append((PRESET_LABELS[name], *rmse, np.mean(rmse)))
    lines = ["| sim | " + " | ".join(JOINTS[:5]) + " | mean |", "|" + "---|" * 7]
    lines += ["| " + r[0] + " | " + " | ".join(f"{v:.2f}°" for v in r[1:]) + " |" for r in rows]
    table = "\n".join(lines)
    print("Held-out unfold move, position RMSE vs real:\n" + table)
    (out / "real_vs_sim.md").write_text("Held-out unfold move (not used for fitting), position RMSE vs real arm:\n\n" + table + "\n")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(5, 2, figsize=(14, 13))
    for j in range(5):
        # left: unfold move (held out)
        t = np.arange(len(idx)) * DT
        ax[j, 0].plot(t, np.degrees(pos[idx, j]), "k", lw=2, label="real arm")
        for name, (q, _) in sims.items():
            ax[j, 0].plot(t, np.degrees(q[:, j]), lw=1, label=PRESET_LABELS[name])
        ax[j, 0].set_ylabel(f"{JOINTS[j]}\n(deg)")
        # right: the +10 / -10 deg steps of this joint
        k = np.where(np.isin(seg, [f"{JOINTS[j]}:step+10", f"{JOINTS[j]}:step+0", f"{JOINTS[j]}:step-10"]))[0]
        k = k[k >= np.where(seg == f"{JOINTS[j]}:step+10")[0][0]]
        k = k[: int(4.5 / DT)]
        t2 = np.arange(len(k)) * DT
        ax[j, 1].plot(t2, np.degrees(goal[k, j]), "k:", lw=1, label="goal")
        ax[j, 1].plot(t2, np.degrees(pos[k, j]), "k", lw=2, label="real arm")
        for name in ("default_12v", "my_arm"):
            q, _ = simulate(PRESETS[name], goal[k], pos[k[0]])
            ax[j, 1].plot(t2, np.degrees(q[:, j]), lw=1, label=PRESET_LABELS[name])
    ax[0, 0].set_title("Unfold from rest (held out, not used for fitting)")
    ax[0, 1].set_title("10° steps on each joint")
    ax[0, 0].legend(fontsize=8)
    ax[0, 1].legend(fontsize=8)
    ax[-1, 0].set_xlabel("s")
    ax[-1, 1].set_xlabel("s")
    fig.tight_layout()
    fig.savefig(out / "real_vs_sim.png", dpi=95)
    print("wrote results/real_vs_sim.png and .md")


if __name__ == "__main__":
    main()
