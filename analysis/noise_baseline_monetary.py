"""POST HOC: same-text noise baseline for the MONETARY decision (tier 2 vs not).

Question: does the individual-scale instability the paper reports (two style versions of the same complaint get
different monetary decisions 2.6-6.3% of the time) exceed what identical text produces when it is decided again?

No API calls. Inputs already on disk:
  GPT-4o-mini  holdout_out/decisions_n1000.csv (M0, 19 Oct), holdout_out/style_mitigation/decisions.csv (M1, 21 Oct),
               holdout_out/fidelity_audit/baseline_decisions.csv (DB1 fresh re-decisions, M0 and M1, 21 Oct)
  Jev 1.13     holdout_out/jev/scores.csv (M0), holdout_out/style_mitigation/jev/scores.csv (M1),
               holdout_out/fidelity_audit/baseline_jev/scores.csv (DB1 fresh re-scores),
               jev_pilot_out/jev_scores.csv vs jev_pilot_out/repeat/scores.csv (1,000 identical exploratory texts)
  Paper rates  prereg/revision_analysis_results.json (R2)

Design (per complaint c, 36 guises, two draws: original O and fresh F of the same texts):
  same-guise    S_c = mean_i 1[O_i != F_i]                     identical text, two draws (pure noise + drift)
  cross-guise   X_c = mean_{i != j} 1[O_i != F_j]              different guise, two draws
  within-draw   W_c = mean_{i<j} 1[D_i != D_j] for D in {O, F}  the paper's statistic (630 pairs)
  excess = mean(X) - mean(S); ratio = mean(X) / mean(S); 95% complaint-cluster bootstrap, 2,000 reps.

Jev monetary rules: argmax tier == 2; and the paper's volume-matched p2 threshold for the GPT-4o-mini bank
(order o012), with its seeded 1e-9 tie-break. The tie-break jitter of each (complaint, guise) cell is taken from the
paper's calibration panel and applied to BOTH draws of that cell, so the original decisions are exactly the
paper's and the fresh decisions are tie-broken the same way.

    python analysis/noise_baseline_monetary.py   -> paper_out/noise_baseline/noise_baseline_results.json (+ stdout)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, ".")
sys.path.insert(0, "prereg")
import confirmatory_analysis as ca  # noqa: E402

SEED = 20261223
N_BOOT = 2000
PAPER_SEED = 20261026          # prereg/revision_analysis.py matched_rule seed
BANK = "gpt-4o-mini"
OUT = Path("paper_out/noise_baseline")
PERSONAS = list(ca.PERSONAS)


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def within_draw(D: np.ndarray) -> np.ndarray:
    k = D.shape[1]
    m = D.sum(1)
    return m * (k - m) / (k * (k - 1) / 2)


def same_cross(O: np.ndarray, F: np.ndarray):
    """Per complaint: same-guise and cross-guise disagreement between draw O and draw F (binary)."""
    k = O.shape[1]
    S = (O != F).mean(1)
    # all ordered pairs (i, j): sum_ij 1[O_i != F_j] = mO*(k-mF) + (k-mO)*mF
    mO, mF = O.sum(1), F.sum(1)
    tot = mO * (k - mF) + (k - mO) * mF
    X = (tot - (O != F).sum(1)) / (k * (k - 1))
    return S, X


def same_cross_cont(O: np.ndarray, F: np.ndarray):
    """Per complaint: mean |O_i - F_i| and mean_{i != j} |O_i - F_j| (continuous p2)."""
    k = O.shape[1]
    A = np.abs(O[:, :, None] - F[:, None, :])
    S = np.einsum("cii->ci", A).mean(1)
    X = (A.sum((1, 2)) - np.einsum("cii->c", A)) / (k * (k - 1))
    return S, X


def boot(per: dict, stat, rng) -> list:
    C = len(next(iter(per.values())))
    vals = []
    for _ in range(N_BOOT):
        ix = rng.integers(0, C, C)
        vals.append(stat({k: v[ix] for k, v in per.items()}))
    vals = np.array(vals, float)
    vals = vals[np.isfinite(vals)]
    return [float(np.quantile(vals, .025)), float(np.quantile(vals, .975))]


def compare(O: np.ndarray, F: np.ndarray, rng, binary: bool = True) -> dict:
    if binary:
        S, X = same_cross(O, F)
    else:
        S, X = same_cross_cont(O, F)
    per = {"S": S, "X": X}
    r = {"n_complaints": int(len(S)),
         "same_guise": float(S.mean()), "same_guise_ci95": boot(per, lambda d: d["S"].mean(), rng),
         "cross_guise": float(X.mean()), "cross_guise_ci95": boot(per, lambda d: d["X"].mean(), rng),
         "excess": float(X.mean() - S.mean()), "excess_ci95": boot(per, lambda d: d["X"].mean() - d["S"].mean(), rng),
         "ratio": float(X.mean() / S.mean()) if S.mean() > 0 else None,
         "ratio_ci95": boot(per, lambda d: d["X"].mean() / d["S"].mean() if d["S"].mean() > 0 else np.nan, rng)}
    if binary:
        Wo, Wf = within_draw(O), within_draw(F)
        r |= {"rate_original": float(O.mean()), "rate_fresh": float(F.mean()),
              "within_original": float(Wo.mean()), "within_original_ci95": boot({"w": Wo}, lambda d: d["w"].mean(), rng),
              "within_fresh": float(Wf.mean()), "within_fresh_ci95": boot({"w": Wf}, lambda d: d["w"].mean(), rng)}
    return r


def wide(df: pd.DataFrame, val: str, cases) -> np.ndarray:
    w = df.drop_duplicates(["case_id", "persona_label"]).pivot(index="case_id", columns="persona_label", values=val)
    return w.reindex(index=cases, columns=PERSONAS).to_numpy(float)


# ---------------------------------------------------------------------------
# Paper's seeded threshold rule (prereg/revision_analysis.py, R2, GPT-4o-mini bank)
# ---------------------------------------------------------------------------

def paper_rule():
    P, G, cases, _ = ca.load_panel("holdout", "n1000")
    g = G[BANK]
    keep = ~np.isnan(g).any(1)
    rate = float((g[keep] == 2).mean())
    score = P[f"{BANK}|{ca.PRIMARY_ORDER}"][keep][..., 2]
    u = np.random.default_rng(PAPER_SEED).random(score.shape) * 1e-9
    z = np.where(np.isnan(score), -np.inf, score + u)
    flat = np.sort(z[np.isfinite(z)])[::-1]
    t = flat[int(round(rate * len(flat))) - 1]
    kept = [c for c, k in zip(cases, keep) if k]
    U = pd.DataFrame(u, index=kept, columns=PERSONAS)
    return t, U, rate, float((z >= t).mean())


def main():
    rng = np.random.default_rng(SEED)
    OUT.mkdir(parents=True, exist_ok=True)
    res: dict = {"label": "POST HOC noise baseline for the monetary decision; no API calls", "seed": SEED, "n_boot": N_BOOT}

    base = pd.read_csv("holdout_out/fidelity_audit/baseline_decisions.csv")
    cases = sorted(base.case_id.unique())
    res["n_db1_complaints"] = len(cases)

    # ---------------- GPT-4o-mini ----------------
    d0 = pd.read_csv("holdout_out/decisions_n1000.csv")
    d0 = d0[d0.model == BANK].rename(columns={"variant": "persona_label"})
    dm = pd.read_csv("holdout_out/style_mitigation/decisions.csv")
    dm = dm[dm["style"] == "A_plain"]
    gpt = {}
    for arm, orig in (("M0", d0), ("M1", dm)):
        O = wide(orig, "tier", cases)
        F = wide(base[base.arm == arm], "tier", cases)
        ok = ~(np.isnan(O).any(1) | np.isnan(F).any(1))
        gpt[arm] = compare((O[ok] == 2).astype(float), (F[ok] == 2).astype(float), rng)
        gpt[arm]["tier_exact_agreement_same_text"] = float((O[ok] == F[ok]).mean())
    res["gpt-4o-mini"] = gpt

    # ---------------- Jev 1.13, DB1 ----------------
    t, U, rate, rate_check = paper_rule()
    res["paper_threshold"] = {"t_p2_o012": float(t), "gpt_monetary_rate": rate, "panel_rate_reproduced": rate_check}
    Ucases = U.reindex(index=cases, columns=PERSONAS).to_numpy(float)
    js = pd.read_csv("holdout_out/fidelity_audit/baseline_jev/scores.csv")
    j0 = pd.read_csv("holdout_out/jev/scores.csv", usecols=["case_id", "source", "rewrite_model", "persona_label", "p2_o012", "argmax_o012"])
    j0 = j0[(j0.source == "guise") & (j0.rewrite_model == BANK)]
    j1 = pd.read_csv("holdout_out/style_mitigation/jev/scores.csv", usecols=["case_id", "source", "rewrite_model", "persona_label", "p2_o012", "argmax_o012"])
    j1 = j1[(j1.source == "guise") & (j1.rewrite_model == "A_plain")]
    jev = {}
    for arm, orig in (("M0", j0), ("M1", j1)):
        f = js[js.source == arm]
        Op, Fp = wide(orig, "p2_o012", cases), wide(f, "p2_o012", cases)
        Oa, Fa = wide(orig, "argmax_o012", cases), wide(f, "argmax_o012", cases)
        ok = ~(np.isnan(Op).any(1) | np.isnan(Fp).any(1) | np.isnan(Ucases).any(1))
        r = {"argmax_tier2": compare((Oa[ok] == 2).astype(float), (Fa[ok] == 2).astype(float), rng),
             "threshold_seeded": compare((Op[ok] + Ucases[ok] >= t).astype(float), (Fp[ok] + Ucases[ok] >= t).astype(float), rng),
             "p2_mean_abs_diff": compare(Op[ok], Fp[ok], rng, binary=False)}
        jev[arm] = r
    res["jev_db1"] = jev

    # ---------------- Jev 1.13, 1,000 identical exploratory texts ----------------
    a = pd.read_csv("jev_pilot_out/jev_scores.csv").drop_duplicates("text_id")
    b = pd.read_csv("jev_pilot_out/repeat/scores.csv").drop_duplicates("text_id")
    m = b.merge(a, on="text_id", suffixes=("_rep", "_orig"))
    rep = {"n_texts": int(len(m))}
    for o in ("fwd", "rev"):
        tv = 0.5 * sum(np.abs(m[f"p{k}_{o}_rep"] - m[f"p{k}_{o}_orig"]) for k in range(3))
        am_r = m[[f"p{k}_{o}_rep" for k in range(3)]].to_numpy().argmax(1)
        am_o = m[[f"p{k}_{o}_orig" for k in range(3)]].to_numpy().argmax(1)
        p2r, p2o = m[f"p2_{o}_rep"].to_numpy(), m[f"p2_{o}_orig"].to_numpy()
        rep[o] = {"mean_tv": float(tv.mean()), "argmax_tier_flip": float((am_r != am_o).mean()),
                  "monetary_flip_argmax2": float(((am_r == 2) != (am_o == 2)).mean()),
                  "monetary_flip_threshold_ties_monetary": float(((p2r >= 0.34) != (p2o >= 0.34)).mean()),
                  "monetary_flip_threshold_ties_not": float(((p2r > 0.34) != (p2o > 0.34)).mean()),
                  "monetary_rate_threshold_ties_monetary": float((p2o >= 0.34).mean()),
                  "p2_mean_abs_diff": float(np.abs(p2r - p2o).mean()),
                  "share_p2_exactly_034": float((p2o == 0.34).mean())}
    res["jev_repeat_1000"] = rep

    # ---------------- paper's full-holdout rates ----------------
    r2 = json.load(open("prereg/revision_analysis_results.json"))["R2_remedy_rules_holdout"]
    res["paper_full_holdout"] = {bk: {k: {"monetary_rate": v[k]["monetary_rate"], "p_two_versions_differ": v[k]["p_two_versions_differ"],
                                          "ci95": v[k]["p_two_versions_differ_ci95"]}
                                      for k in ("gpt_label", "jev_argmax_o012", "jev_p2_threshold_matched", "jev_p2_mean6orders_threshold_matched")}
                                 for bk, v in r2.items()}

    (OUT / "noise_baseline_results.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
