# Same-text noise baseline for the monetary decision (post hoc)

**Status:** post hoc, not pre-registered. No API calls were made; every input was already on disk. Script: `analysis/noise_baseline_monetary.py`. Full output: `noise_baseline_results.json`. Bootstrap: 2,000 complaint-cluster resamples, seed 20261223.

**Question.** The paper reports that two style versions (guises) of the same complaint receive different monetary decisions (tier 2 vs not) 2.6–6.3% of the time. Is that more than identical text produces when it is decided twice?

**Design.** The DB1 same-day baseline (pre-registration 5) used 100 random complaints from the first 500 holdout complaints, with all 36 guises from the GPT-4o-mini rewrite bank. Each guise was decided twice:
- the **original** decision: M0 on 19 Oct, M1 (style A_plain) on 21 Oct;
- the **fresh** DB1 decision: 21 Oct, with a new cache so every call was new.

For each complaint:
- **same-guise** = P(original of guise *i* ≠ fresh of guise *i*). This is identical text over two draws, so it measures noise (plus any drift between the two days).
- **cross-guise** = P(original of guise *i* ≠ fresh of guise *j*), *i* ≠ *j*. This is different text over the same two draws.
- **excess** = cross-guise − same-guise. **ratio** = cross-guise / same-guise.
- **within-draw** = the paper's statistic: P(two guises differ) over all 630 pairs, computed inside one draw.

**Jev monetary rules.**
- **argmax tier = 2**, order o012.
- **seeded threshold**: the paper's volume-matched p2 threshold for the GPT-4o-mini bank (t = 0.34, o012, seeded 10⁻⁹ tie-break; it reproduces the 8.594% panel rate). Each (complaint, guise) cell keeps its tie-break jitter from the paper's calibration panel, and that jitter is applied to both draws of the cell. The original decisions are therefore exactly the paper's. For M1 the same fixed threshold is applied; it was not re-matched to M1 volume.

## GPT-4o-mini (single label, temperature 0), DB1, 100 complaints × 36 guises

| Arm | Monetary rate (orig / fresh) | Same guise, two draws | Cross guise, two draws | Excess (pp) | Ratio | Within-draw, orig / fresh |
|---|---|---|---|---|---|---|
| M0 as written (19 Oct vs 21 Oct) | 9.2% / 9.2% | 0.81% [0.39, 1.28] | 4.66% [2.46, 7.12] | **+3.86 [2.00, 5.91]** | **5.8 [4.1, 8.8]** | 4.56% / 4.75% |
| M1 standardised (21 Oct vs 21 Oct) | 7.7% / 7.9% | 0.83% [0.36, 1.42] | 5.30% [3.16, 7.90] | **+4.46 [2.53, 6.76]** | **6.4 [4.1, 11.8]** | 5.33% / 5.26% |

The exact tier agreement on identical text was 97.2% (M0) and 97.6% (M1), matching the DB1 results already reported.

## Jev 1.13, DB1, same 100 complaints × 36 guises

| Arm, rule | Monetary rate (orig / fresh) | Same guise | Cross guise | Excess (pp) | Ratio | Within-draw, orig / fresh |
|---|---|---|---|---|---|---|
| M0, argmax = 2 | 7.8% / 8.0% | 0.83% [0.28, 1.53] | 2.19% [0.71, 4.02] | **+1.36 [0.29, 2.69]** | **2.6 [1.7, 3.9]** | 2.22% / 2.17% |
| M0, seeded threshold | 9.7% / 9.8% | 0.72% [0.19, 1.42] | 3.02% [1.30, 5.01] | **+2.30 [0.98, 3.73]** | **4.2 [2.6, 10.2]** | 3.07% / 2.94% |
| M1, argmax = 2 | 8.3% / 8.2% | 1.08% [0.47, 1.86] | 3.20% [1.50, 5.17] | **+2.11 [0.91, 3.50]** | **3.0 [2.1, 4.3]** | 3.38% / 3.00% |
| M1, seeded threshold | 10.7% / 10.8% | 1.06% [0.39, 1.92] | 4.07% [1.83, 6.34] | **+3.02 [1.23, 5.12]** | **3.9 [2.3, 7.7]** | 4.10% / 4.06% |

**Continuous check: mean absolute difference in p2**

| Arm | Same guise | Cross guise | Excess | Ratio |
|---|---|---|---|---|
| M0 | 0.0062 [0.0046, 0.0079] | 0.0218 [0.0164, 0.0278] | +0.0156 [0.0115, 0.0199] | 3.5 [3.2, 3.8] |
| M1 | 0.0065 [0.0049, 0.0083] | 0.0237 [0.0170, 0.0306] | +0.0172 [0.0126, 0.0224] | 3.6 [3.2, 4.1] |

## Jev 1.13: re-scoring of 1,000 identical exploratory texts

These are pilot texts, not the DB1 complaints. Because they are not all 36 guises of each complaint, they give only the same-text rate.

| Order | Mean TV | Argmax tier flip | Monetary flip, argmax = 2 | Monetary flip, p2 ≥ 0.34 (ties monetary / not) | Mean \|Δp2\| |
|---|---|---|---|---|---|
| forward (o012) | 0.021 | 2.5% | 0.9% | 0.8% / 0.8% | 0.0063 |
| reverse (o210) | 0.020 | 2.6% | 0.8% | 0.8% / 0.7% | 0.0069 |

The reproduced TV and tier-flip figures match the paper's (0.020/0.021; 2.5%). Most tier flips are between tiers 0 and 1, so only about 0.8% of re-scores change the monetary decision. This agrees with the DB1 same-guise rates above.

## GPT-5-mini

**No repeat decisions on identical text exist.**
- On the holdout, GPT-5-mini decided each guise once. The 5-complaint smoke run (`decisions_n5.csv`) was reused from the LLM cache by the full run, so it agrees 100% by construction and is not a second draw.
- GPT-5-mini was not part of DB1, the style mitigation or the fidelity audit.
- The February exploratory runs (`output/results_persona_decisions_*.csv`) do contain GPT-5-mini decisions for the same (complaint, persona) key in several files, and tiers differ for 5,945 of 90,360 keys. Those files store no texts or prompts, and the prompts changed during development, so they cannot be shown to be repeats on identical text. I did not use them.

The GPT-5-mini figure of 6.3% therefore has no measured noise baseline.

## Paper's full-holdout rates (R2, 1,000 complaints × 36 guises, within one draw)

| Claim in paper | Bank | Decider / rule | Monetary rate | P(two guises differ) |
|---|---|---|---|---|
| 3.8% | GPT-4o-mini | GPT-4o-mini label | 8.59% | 3.78% [3.10, 4.44] |
| 3.3% | GPT-4o-mini | Jev p2 threshold, matched (seeded) | 8.59% | 3.32% [2.66, 3.96] |
| 3.2% | GPT-4o-mini | Jev p2 averaged over 6 orders, matched | 8.59% | 3.24% [2.60, 3.92] |
| (not in headline) | GPT-4o-mini | Jev argmax = 2 | 6.58% | 2.53% [1.95, 3.12] |
| **6.3%** (upper end of "2.6–6.3%") | GPT-5-mini | GPT-5-mini label | 11.44% | 6.33% [5.48, 7.30] |
| **2.6%** (lower end) | GPT-5-mini | Jev p2 threshold, matched (seeded) | 11.44% | 2.62% [2.04, 3.24] |
| — | GPT-5-mini | Jev p2 averaged over 6 orders, matched | 11.44% | 2.38% [1.87, 2.99] |
| — | GPT-5-mini | Jev argmax = 2 | 7.94% | 1.74% [1.32, 2.19] |

The 100 DB1 complaints differ a little from the full panel in within-draw rate: 4.6% vs 3.8% for the GPT-4o-mini label, and 3.1% vs 3.3% for the Jev threshold. The comparison above is made on the same complaints, so this does not affect it.

## Conclusion

On the same 100 complaints, two different guises disagree on the monetary decision much more often than the same guise decided twice. For GPT-4o-mini the excess is 3.9 pp [2.0, 5.9] as written and 4.5 pp [2.5, 6.8] standardised, about 6 times the identical-text rate (5.8 [4.1, 8.8] and 6.4 [4.1, 11.8]). Identical-text noise is about 0.8% for both systems. For Jev the excess is smaller but still clearly above zero: 1.4 pp [0.3, 2.7] (argmax) and 2.3 pp [1.0, 3.7] (paper's seeded threshold) as written, a ratio of 2.6–4.2. The continuous p2 check agrees (ratio 3.5 [3.2, 3.8]).

So the individual-scale instability is not explained by re-decision noise. About 83–84% of GPT-4o-mini's guise disagreement, and 62–76% of Jev's, is over and above noise. For M0 the noise estimate includes any drift between 19 and 21 Oct, which makes the baseline conservative.

Two limits:
- This shows that the instability is caused by the change of wording, not by noise. It does not show that the wording carried no fact changes; the fidelity audit (FA3) addresses that separately.
- There is no noise baseline for GPT-5-mini, which is the source of the 6.3% upper figure.
