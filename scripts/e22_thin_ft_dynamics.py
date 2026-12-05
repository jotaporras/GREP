import ast, sys, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
S = sys.argv[1]
RUNS = [  # label, file, total optimizer steps, color
 ("thin + half of geo_v2_mix  (aqxsdtxm, 6,746 rows)", "dyn_e22-thinmix-ft-11417255.txt", 3373, "#2a78d6"),
 ("half of geo_v2_mix only, control  (kxa7k4mb, 4,378 rows)", "dyn_e22-mixhalf-ft-11417256.txt", 2189, "#eb6834"),
 ("thin only, pilot  (6xyxobox, 2,368 rows)", "dyn_e22-geo-thin-ft-11414126.txt", 1184, "#1baf7a"),
]
PAN = [("loss", "training loss", True), ("grad_norm", "gradient norm", True),
       ("graph_acc/answer_nodes", "graph_acc/answer_nodes", False), ("entropy", "entropy", False),
       ("mean_token_accuracy", "mean token accuracy", False), ("learning_rate", "learning rate", False)]
def load(f):
    tr, ev = [], []
    for line in open(f"{S}/{f}", errors="ignore"):
        try: d = {k: float(v) for k, v in ast.literal_eval(line.strip()).items()}
        except Exception: continue
        (ev if "eval_loss" in d else tr).append(d) if ("loss" in d or "eval_loss" in d) else None
    return tr, ev
def smooth(y, w):
    k = np.ones(w) / w
    pad = np.pad(y, (w // 2, w - 1 - w // 2), mode="edge")
    return np.convolve(pad, k, mode="valid")
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#8a8a86", "axes.labelcolor": "#3a3a38", "xtick.color": "#3a3a38", "ytick.color": "#3a3a38"})
fig, axes = plt.subplots(2, 3, figsize=(15, 7.6), facecolor="#fcfcfb")
print("run | n log points | steps/point | loss first 10% | loss last 10% | answer_nodes first 10% | last 10% | grad_norm median | grad_norm max | eval_loss")
for label, f, total, c in RUNS:
    tr, ev = load(f)
    x = np.array([d["epoch"] * total for d in tr])
    for ax, (key, title, logy) in zip(axes.ravel(), PAN):
        y = np.array([d.get(key, np.nan) for d in tr])
        if key != "learning_rate":
            ax.plot(x, y, color=c, lw=0.8, alpha=0.25)
            ax.plot(x, smooth(y, 9), color=c, lw=2, label=label)
        else:
            ax.plot(x, y, color=c, lw=2, label=label)
        if key == "loss" and ev:
            ax.plot([total], [ev[-1]["eval_loss"]], marker="D", ms=8, color=c, mec="#fcfcfb", mew=2, ls="none")
        ax.set_title(title, loc="left", fontsize=11, color="#0b0b0b"); ax.set_facecolor("#fcfcfb")
        ax.grid(True, color="#e4e3df", lw=0.6); ax.set_axisbelow(True)
        if logy: ax.set_yscale("log")
        ax.set_xlabel("optimizer step (2 rows per step)")
    n = len(tr); k = max(1, n // 10)
    L = np.array([d["loss"] for d in tr]); A = np.array([d["graph_acc/answer_nodes"] for d in tr]); G = np.array([d["grad_norm"] for d in tr])
    print(f"{label} | {n} | {total/n:.1f} | {L[:k].mean():.4f} | {L[-k:].mean():.4f} | {A[:k].mean():.4f} | {A[-k:].mean():.4f} | {np.median(G):.3f} | {G.max():.1f} | {ev[-1]['eval_loss'] if ev else float('nan'):.4f}")
    print("   lr max", max(d["learning_rate"] for d in tr), "lr first", tr[0]["learning_rate"], "epoch first", tr[0]["epoch"], "eval keys", {k2: v for k2, v in (ev[-1] if ev else {}).items() if k2.startswith(("eval_loss", "graph_acc", "eval_mean"))})
h, l = axes[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.955), fontsize=10)
fig.suptitle("e22 warm-start fine-tunes from e22a_grep__lg: training dynamics  (thin line = logged value, thick line = 9-point mean, diamond = eval loss at the end)",
             x=0.01, ha="left", fontsize=11.5, color="#0b0b0b")
fig.tight_layout(rect=(0, 0, 1, 0.91))
OUT = sys.argv[2] if len(sys.argv) > 2 else f"{S}/e22_thin_ft_dynamics.png"
fig.savefig(OUT, dpi=150, facecolor="#fcfcfb")
