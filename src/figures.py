"""Paper figures from results/conformal_raw_<model>.csv.

Fig 1: share of splits where the per-direction promise is broken (worst of the two
       directions, in either input order), per method, at each alpha.
Fig 2: mean test risk per direction (text-wrong / image-wrong) in each input order,
       alpha = 0.10, with the target line.
Usage: python src/figures.py <model>
"""
import sys, pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

C = {"text": "#257de0", "image": "#f47230", "third": "#00b894", "grey": "#8c8c8c",
     "ink": "#191919", "ink2": "#666666"}
SHORT = {"B: uncertainty-abstain (marginal)": "Uncertainty\nabstain",
         "Ours-P3: referee, marginal CRC": "Referee\nmarginal",
         "Ours-C1: referee, per-direction": "Referee\nper-direction",
         "Ours-C1+: per-direction + both-bad": "Referee\nper-group",
         "Ours-full: per-direction + both-bad, both orders": "Referee per-group\n+ both orders"}
plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#bdbdbd", "axes.labelcolor": C["ink"],
                     "xtick.color": C["ink2"], "ytick.color": C["ink2"], "axes.spines.top": False,
                     "axes.spines.right": False})


def main(model):
    D = pd.read_csv(f"results/conformal_raw_{model}.csv")
    D = D[D.method.isin(SHORT)]
    # Fig 1
    W = (D.groupby(["alpha", "method", "split"])["viol_worst_group"].max()
         .groupby(["alpha", "method"]).mean().unstack(0).loc[list(SHORT)])
    fig, ax = plt.subplots(figsize=(6.4, 2.8))
    x = np.arange(len(W)); w = 0.26
    for k, (a, col) in enumerate(zip(W.columns, [C["text"], C["image"], C["third"]])):
        b = ax.bar(x + (k - 1) * w, W[a], w - 0.03, color=col, label=f"α = {a:.2f}")
    ax.axhline(0.10, ls="--", lw=1, color=C["ink2"]); ax.text(len(W) - .45, 0.12, "δ = 0.10", color=C["ink2"], ha="right")
    ax.set_xticks(x, [SHORT[m] for m in W.index]); ax.set_ylim(0, 1.05)
    ax.set_ylabel("Splits where any conflict group\nbreaks the target (either order)")
    ax.legend(frameon=False, ncol=3, loc="upper right", bbox_to_anchor=(1, 1.15))
    ax.grid(axis="y", color="#ececec", lw=.6); ax.set_axisbelow(True)
    fig.tight_layout(); fig.savefig(f"results/fig1_violations_{model}.png", dpi=200); plt.close(fig)
    # Fig 2
    a = 0.10; E = D[D.alpha == a]
    fig, axs = plt.subplots(1, 2, figsize=(7.6, 2.9), sharey=True)
    for ax, order in zip(axs, ["image_first", "claim_first"]):
        G = E[E.order == order].groupby("method")[["risk_text_wrong", "risk_image_wrong", "risk_both_bad"]]
        m, s = G.mean().loc[list(SHORT)], G.std().loc[list(SHORT)]
        x = np.arange(len(m))
        for k, (col, colr, lab) in enumerate([("risk_text_wrong", C["text"], "text is wrong"),
                                              ("risk_image_wrong", C["image"], "image is wrong"),
                                              ("risk_both_bad", C["third"], "both are bad")]):
            ax.bar(x + (k - 1) * .26, m[col], .24, yerr=s[col], color=colr, label=lab,
                   error_kw=dict(lw=.8, ecolor=C["ink2"]))
        ax.axhline(a, ls="--", lw=1, color=C["ink2"])
        ax.set_xticks(x, [SHORT[k] for k in m.index], fontsize=6.5)
        ax.set_title("image first" if order == "image_first" else "claim first", fontsize=9, color=C["ink"])
        ax.grid(axis="y", color="#ececec", lw=.6); ax.set_axisbelow(True)
    axs[0].set_ylabel(f"Test risk per group (α = {a:.2f})"); axs[0].legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(f"results/fig2_direction_risk_{model}.png", dpi=200); plt.close(fig)


if __name__ == "__main__":
    main(sys.argv[1])
