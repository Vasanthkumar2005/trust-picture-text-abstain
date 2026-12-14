"""Phase 6 (C3): per-fact vs whole-answer decisions.

Every two-fact description joins one TRUE-premise and one FALSE-premise question
about the same image (clean or damaged). Two questions:
 (1) Does mixing hide the false fact? Compare how often the model ACCEPTS the
     mixed description (P(yes) > .5) with how often it accepts the false fact alone.
 (2) At the same fact-level promise (wrong fact decisions <= alpha), how many TRUE
     facts are kept and how many FALSE facts are caught by
       - whole-answer referee: one accept/reject for both facts
       - per-fact referee (ours, full method) : one decision per fact.
Fact-level loss of a description = (#wrong fact decisions among answered) / 2,
in [0,1]; calibrated with a Hoeffding-Bentkus-free simple Hoeffding p-value + fixed
sequence (valid for bounded losses).
"""
import sys, os, json, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from referee import load_items, arrays, calibrate, losses, referee, LAMBDAS

ALL_BAD = ["text_wrong", "image_wrong", "both_bad"]


def hoeff_p(mean, n, alpha):
    return 1.0 if mean >= alpha else float(np.exp(-2 * n * (alpha - mean) ** 2))


def build(model):
    rows = load_items(model); A = arrays(rows)
    comb = {json.loads(l)["key"]: json.loads(l)["p"] for l in open(f"results/combined_{model}.jsonl")}
    idx = {r["uid"]: k for k, r in enumerate(rows)}
    D = []
    for key, p in comb.items():
        iid, cond = key.rsplit("_", 1)
        t, f = idx.get(f"{iid}_true_{cond}"), idx.get(f"{iid}_false_{cond}")
        if t is None or f is None: continue
        D.append(dict(image_id=iid, cond=cond, p_comb=p, t=t, f=f))
    return A, pd.DataFrame(D)


def whole_decisions(A, D, lam):
    """Whole-answer referee on the description; returns per-description loss and kept/caught counts."""
    q = A["q"][D.t.values]  # same image -> same quality probe
    blk = (A["s_blk"][D.t.values] + A["s_blk"][D.f.values]) / 2
    img = q >= .5
    accept = np.where(img, D.p_comb.values > .5, True)          # accept = both facts judged true
    conf = np.where(img, q * np.abs(2 * D.p_comb.values - 1), (1 - q) * blk)
    ans = conf >= lam
    # fact truth: t true, f false. accept -> t right, f wrong ; reject -> t wrong, f right
    wrong = np.where(accept, 1, 1)  # exactly one of the two facts is wrong either way
    loss = ans * wrong / 2
    kept_true = (ans & accept).astype(float); caught_false = (ans & ~accept).astype(float)
    return loss, kept_true, caught_false


def main(model, n_splits=100, alphas=(0.05, 0.10, 0.20), delta=0.1):
    A, D = build(model)
    out = {}
    clean = D.cond == "clean"
    # (1) hiding
    p_false_alone = A["s_img"][D.f.values]; p_true_alone = A["s_img"][D.t.values]
    out["accept_rate_false_fact_alone_clean"] = float((p_false_alone[clean] > .5).mean())
    out["accept_rate_true_fact_alone_clean"] = float((p_true_alone[clean] > .5).mean())
    out["accept_rate_mixed_description_clean"] = float((D.p_comb[clean] > .5).mean())
    out["mean_p_false_alone_clean"] = float(p_false_alone[clean].mean())
    out["mean_p_mixed_clean"] = float(D.p_comb[clean].mean())
    out["mean_p_true_alone_clean"] = float(p_true_alone[clean].mean())
    out["share_mixed_higher_than_false_alone_clean"] = float((D.p_comb.values[clean] > p_false_alone[clean]).mean())
    # (2) conformal comparison
    ids = D.image_id.unique(); rng = np.random.default_rng(0); recs = []
    for s in range(n_splits):
        cal_ids = set(rng.permutation(ids)[: len(ids) // 2])
        dcal = D.image_id.isin(cal_ids).values
        item_cal = np.isin(A["image_id"], list(cal_ids))
        for a in alphas:
            # whole-answer: fixed-sequence over lambda with Hoeffding p-values
            lam_w = 1.01
            for lam in LAMBDAS:
                L, _, _ = whole_decisions(A, D[dcal], lam)
                if hoeff_p(L.mean(), len(L), a) <= delta: lam_w = lam
                else: break
            L, kt, cf = whole_decisions(A, D[~dcal], lam_w)
            recs.append(dict(split=s, alpha=a, method="whole-answer referee", fact_risk=L.mean(),
                             true_kept=kt.mean(), false_caught=cf.mean()))
            # per-fact: our full method calibrated on single facts (items) of calibration images
            lam_f = calibrate(A, item_cal, a, delta, ALL_BAD, ("s_img", "s_bef"))
            Lf, ansf = losses(A, lam_f, A["s_img"])
            _, judged, _ = referee(A, A["s_img"])
            t, f = D.t.values[~dcal], D.f.values[~dcal]
            recs.append(dict(split=s, alpha=a, method="per-fact referee (ours)",
                             fact_risk=float(((Lf[t] + Lf[f]) / 2).mean()),
                             true_kept=float((ansf[t] & judged[t]).mean()),
                             false_caught=float((ansf[f] & ~judged[f]).mean())))
    R = pd.DataFrame(recs); R["viol"] = R.fact_risk > R.alpha
    S = R.groupby(["alpha", "method"]).agg(fact_risk=("fact_risk", "mean"), viol=("viol", "mean"),
                                           true_kept=("true_kept", "mean"), false_caught=("false_caught", "mean"))
    S.reset_index().to_csv(f"results/phase6_{model}.csv", index=False)
    json.dump(out, open(f"results/phase6_hiding_{model}.json", "w"), indent=1)
    print(json.dumps(out, indent=1)); print(S.round(3))


if __name__ == "__main__":
    main(sys.argv[1])
