import os
import re
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

maps = ["5m_vs_6m", "3s5z_vs_3s6z", "protoss_5_vs_5"]
versions = [
    ("Plain QMIX", "log_"),
    ("Tuned QMIX", "log_tuned_"),
    ("Tuned + shaping (beta=2)", "log_shaped_"),
]

def read_log(path):
    steps, wins, current_step = [], [], None
    with open(path) as f:
        for line in f:
            match = re.search(r"t_env:\s+(\d+)", line)
            if match:
                current_step = int(match.group(1))
            match = re.search(r"test_battle_won_mean:\s+([0-9.]+)", line)
            if match and current_step is not None:
                steps.append(current_step)
                wins.append(float(match.group(1)))
    return steps, wins

os.makedirs("plots", exist_ok=True)
rows = []
fig, axes = plt.subplots(1, len(maps), figsize=(15, 4.5))
for ax, m in zip(axes, maps):
    for name, prefix in versions:
        path = prefix + m + ".txt"
        if not os.path.exists(path):
            print("missing:", path)
            continue
        steps, wins = read_log(path)
        print(f"{path}: {len(wins)} points found")
        ax.plot(steps, wins, label=name)
        last5 = sum(wins[-5:]) / len(wins[-5:])
        rows.append((m, name, steps[-1], wins[-1], max(wins), last5))
    ax.set_title(m)
    ax.set_xlabel("Training steps")
    ax.set_ylabel("Test win rate")
    ax.set_ylim(0, 1.05)
    ax.grid(True)
axes[0].legend()
plt.tight_layout()
plt.savefig("plots/compare_all.png", dpi=150, bbox_inches="tight")

with open("plots/compare.csv", "w") as f:
    f.write("map,version,final_steps,final_win_rate,best_win_rate,last5_mean\n")
    print(f"{'map':15} {'version':26} {'final':>6} {'best':>6} {'last5':>6}")
    for m, name, s, final, best, last5 in rows:
        f.write(f"{m},{name},{s},{final:.3f},{best:.3f},{last5:.3f}\n")
        print(f"{m:15} {name:26} {final:6.3f} {best:6.3f} {last5:6.3f}")
print("Saved plots/compare_all.png and plots/compare.csv")
