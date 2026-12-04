"""Build README.md and the GitHub Pages project site (docs/index.html) from results/summary.json,
so every number in the documentation matches the experiment output."""
import html
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import fraudbench as fb

ROOT = fb.ROOT
S = json.loads((fb.RESULTS_DIR / "summary.json").read_text())
USER, REPO = "sanketpatki12-hue", "cs572-unsupervised-fraud-detection"
REPO_URL = f"https://github.com/{USER}/{REPO}"
PAGE_URL = f"https://{USER}.github.io/{REPO}/"
M = {r["model"]: r for r in S["repeated"]}
ORDER = ["K-Means", "PCA recon.", "Isolation Forest", "LOF", "HBOS", "ECOD", "Ensemble (IF+ECOD+HBOS)"]
N = S["repeated_n_seeds"]
A, E = S["audit"], S["error"]
T = {r["model"]: r for r in S.get("temporal_split", [])}
D2 = {r["model"]: r for r in S.get("second_dataset", [])}
SC = S.get("second_dataset_scenarios", [])
SENS = S.get("sensitivity", [])
best = max(ORDER[:6], key=lambda k: M[k]["AP_mean"])
best_basic = max(["K-Means", "PCA recon."], key=lambda k: M[k]["AP_mean"])
gain = M[best]["AP_mean"] / M[best_basic]["AP_mean"] - 1


def sens(variant, model):
    for r in SENS:
        if r["variant"] == variant and r["model"] == model:
            return r["AP_mean"]
    return float("nan")


def main_rows():
    for k in ORDER:
        r = M[k]
        yield (k, f"{r['AP_mean']:.3f} ± {r['AP_std']:.3f}", f"{100*r['R@0.5%_mean']:.1f}% ± {100*r['R@0.5%_std']:.1f}",
               f"{100*r['R@1%_mean']:.1f}% ± {100*r['R@1%_std']:.1f}", f"{r['ROC_AUC_mean']:.3f}",
               "–" if r.get("seconds_mean") is None else f"{r['seconds_mean']:.1f}")


def extra_rows():
    for k in ORDER:
        if k in T and k in D2:
            t, d = T[k], D2[k]
            yield (k, f"{t['AP']:.3f} [{t['AP_ci_low']:.3f}, {t['AP_ci_high']:.3f}]", f"{100*t['R@0.5%']:.1f}%",
                   f"{d['AP']:.3f}", f"{100*d['R@1%']:.1f}%")


scen_names = sorted({r["scenario"] for r in SC})
def scen_rows():
    for k in ORDER:
        vals = {r["scenario"]: r["recall_top1pct"] for r in SC if r["model"] == k}
        if vals:
            yield (k, *[f"{100*vals[s]:.1f}%" for s in scen_names])


def md_table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] * len(header)) + "|"]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(out)


# --------------------------------------------------------------------------- README
readme = f"""# Beyond Accuracy: Unsupervised Fraud Detection

**CS 572 Unsupervised Machine Learning · Northern Arizona University · Fall 2026**
**Team (Group 7):** Sanket Patki · Dhanush Chowdari
**Project page:** {PAGE_URL}

Fraud investigators can review only a small fraction of transactions. We ask: **which unsupervised
anomaly detector puts the most fraud at the top of the review queue?** Six detectors are fitted on
features only (labels are never used for training) and evaluated on how much fraud they surface in
the top 0.1%, 0.5% and 1% of alerts.

## Key results ({N} stratified 70/30 splits, ULB data)

{md_table(["Detector", "PR-AUC", "Recall @0.5%", "Recall @1%", "ROC-AUC", "Fit+score (s)"], main_rows())}

* **{best}** has the highest and most stable PR-AUC: **+{100*gain:.0f}%** over the best basic baseline ({best_basic}).
* ROC-AUC barely separates the detectors ({min(M[k]['ROC_AUC_mean'] for k in ORDER[:6]):.3f}–{max(M[k]['ROC_AUC_mean'] for k in ORDER[:6]):.3f}); PR-AUC and top-K recall do.
* LOF has the highest mean recall at the larger budgets but the largest spread, and it drops to near-random under a day-1 → day-2 split.
* On the second dataset the ranking flips: K-Means and LOF lead, and compromised-terminal fraud is invisible to all six detectors.
* Sensitivity: ECOD has no hyperparameters and is unaffected by scaling. HBOS (10 bins: {sens('n_bins=10', 'HBOS'):.3f}) and
  Isolation Forest (max_samples=4096: {sens('max_samples=4096', 'Isolation Forest'):.3f}) can beat it when tuned, but picking those
  settings requires labels. Dropping the {int(A['duplicate_rows']):,} duplicate rows lowers every score (ECOD {sens('drop 1,081 duplicate rows', 'ECOD'):.3f}).
* Error analysis: {int(E['missed_by_all_three'])} of {int(E['test_frauds'])} test frauds are missed by IF, ECOD and HBOS; they sit much closer to normal transactions.

### Extra experiments (beyond the proposal)

Day-1 → day-2 split on the ULB data (absolute `Time` column dropped; 95% bootstrap CI), and a second public dataset (ULB Fraud Detection
Handbook simulation, train July → test August 2018, label-free features only):

{md_table(["Detector", "Day 2 PR-AUC [95% CI]", "Day 2 recall @0.5%", "Dataset 2 PR-AUC", "Dataset 2 recall @1%"], extra_rows())}

Recall in the top 1% by simulated fraud scenario (dataset 2):

{md_table(["Detector", *scen_names], scen_rows())}

## Data

| Dataset | Source | Size |
|---|---|---|
| ULB credit-card fraud (Sept 2013, European cardholders) | Public GitHub mirror: `https://raw.githubusercontent.com/jbrownlee/Datasets/master/creditcard.csv.zip` (original: Kaggle `mlg-ulb/creditcardfraud`) | {int(A['rows']):,} rows, {int(A['fraud'])} fraud ({100*A['fraud_rate']:.3f}%) |
| ULB Fraud Detection Handbook simulated transactions | `https://github.com/Fraud-Detection-Handbook/simulated-data-transformed` (one pickle per day) | Jul + Aug 2018: {(D2.get('ECOD', {}).get('train_rows', 0) + D2.get('ECOD', {}).get('test_rows', 0)):,} rows |

Both are downloaded automatically on first run and cached in `data/` (not committed). The ULB mirror has no
header row; the loader names the columns and asserts 284,807 rows and 492 fraud cases. For dataset 2 the
`TERMINAL_ID_RISK_*` columns are excluded because they are computed from fraud labels.

## Methods

| Detector | Family | Anomaly score |
|---|---|---|
| K-Means (k=8) | Basic baseline: clustering | Distance to the nearest centroid |
| PCA reconstruction (10 components) | Basic baseline: projection | Squared reconstruction error |
| Isolation Forest (200 trees) | Isolation | Negative mean path length |
| ECOD | Distribution tails | Empirical-CDF tail probability, summed over features |
| HBOS (20 bins) | Histogram density | Sum of negative log bin densities |
| LOF (k=35, novelty mode, 20k-row fit sample) | Local density | Local outlier factor |
| Ensemble | Rank average | Mean normalised rank of IF, ECOD, HBOS |

Protocol: drop `Class` → stratified 70/30 split (seeds 0–{N-1}) → `StandardScaler` fit on train only → fit
each detector on features → score the test set → only then use labels for PR-AUC, ROC-AUC and precision /
recall at K = 0.1%, 0.5%, 1% of the test set.

## Project page

The site lives in `docs/`. On GitHub: **Settings → Pages → Build and deployment → Deploy from a branch → `main` / `/docs`**.

## How to run

```bash
python -m venv .venv && source .venv/bin/activate      # Python 3.10+
pip install -r requirements.txt
python scripts/02_repeated_splits.py         # main result, ~20 min on 2 CPU cores (LOF dominates)
python scripts/01_data_after_preprocessing.py
python scripts/03_sensitivity.py             # ~12 min
python scripts/04_temporal_split.py          # extra: day 1 -> day 2
python scripts/05_error_analysis.py
python scripts/06_second_dataset.py          # extra: downloads ~110 MB on first run
python scripts/08_stability_figure.py
python scripts/07_collect_results.py         # -> results/summary.json
python scripts/09_build_docs.py              # -> README.md, docs/index.html
```

Tested with Python 3.13, numpy 2.5, pandas 3.0, scipy 1.18, scikit-learn 1.9, pyod 3.6, matplotlib 3.11.

## Repository layout

```
src/fraudbench.py        data loaders, 6 detectors, ensemble, top-K metrics, bootstrap CIs
src/plotstyle.py         figure style
scripts/01–09            one script per experiment / figure / doc build
results/                 CSV outputs, logs and summary.json
figures/                 PNG figures used in the slides and project page
docs/                    GitHub Pages project site
```

## Limitations

* The ULB features V1–V28 are anonymised PCA components, so results are hard to interpret in business terms.
* Only {int(A['test_fraud'])} fraud cases per test split; we therefore report mean ± std over {N} splits.
* LOF is fitted on a 20,000-row random sample for tractability.
* Dataset 2 is simulated; its fraud scenarios are designed, not observed.
* LOF drops to near-random on the day-2 test set (also with other subsamples and k=20); the cause is still under investigation.
* On dataset 2 the ranking flips (K-Means and LOF lead), so the ULB ranking should not be read as universal.

## References

1. Dal Pozzolo et al. *Calibrating Probability with Undersampling for Unbalanced Classification*, IEEE CIDM 2015 (ULB dataset).
2. Liu, Ting & Zhou. *Isolation Forest*, IEEE ICDM 2008.
3. Li et al. *ECOD: Unsupervised Outlier Detection Using Empirical Cumulative Distribution Functions*, IEEE TKDE 2023.
4. Goldstein & Dengel. *Histogram-based Outlier Score (HBOS)*, KI-2012 Poster & Demo Track.
5. Breunig et al. *LOF: Identifying Density-Based Local Outliers*, ACM SIGMOD 2000.
6. Le Borgne et al. *Reproducible Machine Learning for Credit Card Fraud Detection: Practical Handbook*, ULB 2022.
7. Zhao, Nasrullah & Li. *PyOD: A Python Toolbox for Scalable Outlier Detection*, JMLR 2019.
"""
(ROOT / "README.md").write_text(readme)

# --------------------------------------------------------------------------- project page
docs = ROOT / "docs"
(docs / "figures").mkdir(parents=True, exist_ok=True)
for f in ["data_after_preprocessing.png", "per_split_pr_auc.png", "caught_vs_missed.png"]:
    shutil.copy(fb.FIG_DIR / f, docs / "figures" / f)
(docs / ".nojekyll").write_text("")


def h_table(header, rows, highlight=None):
    th = "".join(f"<th>{html.escape(h)}</th>" for h in header)
    trs = []
    for r in rows:
        cls = ' class="hl"' if highlight and r[0] == highlight else ""
        trs.append(f"<tr{cls}>" + "".join(f"<td>{html.escape(str(c))}</td>" for c in r) + "</tr>")
    return f'<div class="tw"><table><thead><tr>{th}</tr></thead><tbody>{"".join(trs)}</tbody></table></div>'


page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Beyond Accuracy: Unsupervised Fraud Detection</title>
<meta name="description" content="CS 572 project: six unsupervised anomaly detectors compared on how much fraud they surface under a fixed review budget.">
<style>
:root{{--bg:#fff;--ink:#15223B;--mut:#4A5872;--card:#F3F6FA;--line:#DCE3EE;--teal:#0F9D8A;--blue:#2F6FDB;--amber:#B86E00;--pink:#D6456A}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--bg);color:var(--ink);font:17px/1.6 system-ui,-apple-system,"Segoe UI",Calibri,sans-serif}}
main{{max-width:1040px;margin:0 auto;padding:0 20px 64px}}
header{{padding:56px 0 28px;border-bottom:1px solid var(--line)}}
.k{{color:var(--teal);font-weight:700;letter-spacing:.14em;font-size:13px;text-transform:uppercase}}
h1{{font-size:clamp(30px,5vw,46px);line-height:1.1;margin:.3em 0 .35em}}h2{{font-size:26px;margin:48px 0 10px}}
.sub{{color:var(--mut);font-size:19px;max-width:760px}}.team{{margin-top:18px;font-weight:600}}
.btns{{display:flex;flex-wrap:wrap;gap:10px;margin-top:18px}}.btn{{display:inline-block;padding:9px 16px;border-radius:8px;border:1px solid var(--blue);color:var(--blue);text-decoration:none;font-weight:600}}
.btn.p{{background:var(--blue);color:#fff}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:14px;margin-top:16px}}
.stat{{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:14px 16px}}.stat b{{display:block;font-size:28px;color:var(--teal)}}.stat span{{color:var(--mut);font-size:14px}}
.tw{{overflow-x:auto;margin:14px 0}}table{{border-collapse:collapse;width:100%;font-size:15px}}th,td{{padding:8px 10px;border-bottom:1px solid var(--line);text-align:right;white-space:nowrap}}
th:first-child,td:first-child{{text-align:left}}thead th{{background:var(--ink);color:#fff}}tr.hl td{{color:var(--teal);font-weight:700}}
figure{{margin:18px 0}}figure img{{width:100%;height:auto;border:1px solid var(--line);border-radius:10px}}figcaption{{color:var(--mut);font-size:14px;margin-top:6px}}
.call{{background:#E7F6F3;border:1px solid var(--teal);border-radius:12px;padding:14px 18px;margin:16px 0}}
ul{{padding-left:22px}}code{{background:var(--card);padding:1px 5px;border-radius:4px;font-size:.92em}}
pre{{background:var(--ink);color:#E8F1FF;padding:16px;border-radius:10px;overflow-x:auto;font-size:14px}}
footer{{color:var(--mut);font-size:14px;border-top:1px solid var(--line);margin-top:56px;padding-top:18px}}
</style></head><body><main>
<header>
<div class="k">CS 572 · Unsupervised Machine Learning · NAU · Fall 2026</div>
<h1>Beyond Accuracy: Unsupervised Fraud Detection</h1>
<p class="sub">If fraud investigators can review only a small fraction of transactions, which unsupervised detector puts the most fraud at the top of their queue?</p>
<div class="team">Sanket Patki · Dhanush Chowdari · Group 7</div>
<div class="btns"><a class="btn p" href="{REPO_URL}">GitHub repository</a><a class="btn" href="#results">Results</a><a class="btn" href="#run">Run it</a></div>
</header>

<h2>The problem</h2>
<p>Only {100*A['fraud_rate']:.2f}% of transactions are fraud, so a model that labels everything legitimate is {100*(1-A['fraud_rate']):.2f}% "accurate" and useless. We rank transactions by anomaly score and measure how much fraud lands in the top 0.1%, 0.5% and 1% of alerts. Labels are never used to train any detector.</p>
<div class="grid">
<div class="stat"><b>{int(A['rows']):,}</b><span>transactions (ULB, public)</span></div>
<div class="stat"><b>{int(A['fraud'])}</b><span>fraud cases ({100*A['fraud_rate']:.3f}%)</span></div>
<div class="stat"><b>6</b><span>unsupervised detectors</span></div>
<div class="stat"><b>{N}</b><span>repeated stratified splits</span></div>
</div>

<h2>Data after preprocessing</h2>
<p>Class is dropped from the inputs, data is split 70/30 with stratification, and features are standardized using training statistics only. No missing values; {int(A['duplicate_rows']):,} duplicate rows were kept (and tested separately).</p>
<figure><img src="figures/data_after_preprocessing.png" alt="Amount, hour-of-day and standardized feature distributions for legitimate and fraud transactions"><figcaption>Fraud amounts skew small, fraud peaks at night, and fraud sits deep in the negative tails of V17, V14 and V12.</figcaption></figure>

<h2 id="results">Results: six detectors, {N} splits</h2>
{h_table(["Detector", "PR-AUC", "Recall @0.5%", "Recall @1%", "ROC-AUC", "Seconds"], main_rows(), highlight=best)}
<div class="call"><b>{best}</b> has the highest and most stable PR-AUC, <b>+{100*gain:.0f}%</b> over the best basic baseline ({best_basic}). ROC-AUC barely separates the detectors; top-K metrics do.</div>
<figure><img src="figures/per_split_pr_auc.png" alt="PR-AUC of each detector on each of the splits"><figcaption>Each dot is one split, the bar is the mean. Basic baselines and LOF swing widely between splits.</figcaption></figure>

<h2>What the detectors miss</h2>
<p>In the top-1% queue ({int(E['k_top1pct'])} alerts), ECOD caught {int(E['caught_ECOD'])}, HBOS {int(E['caught_HBOS'])} and Isolation Forest {int(E['caught_Isolation Forest'])} of {int(E['test_frauds'])} test frauds; {int(E['caught_by_all_three'])} were caught by all three, and {int(E['missed_by_all_three'])} by none.</p>
<figure><img src="figures/caught_vs_missed.png" alt="Distance from the centre of the data for legitimate, caught and missed fraud"><figcaption>Missed frauds look much closer to ordinary transactions than the frauds that are caught.</figcaption></figure>

<h2>Sensitivity</h2>
<ul>
<li>ECOD has no hyperparameters and is unaffected by scaling ({sens('standard scaling, all 30 features','ECOD'):.3f} under every scaling choice).</li>
<li>Tuned HBOS (10 bins: {sens('n_bins=10','HBOS'):.3f}) and Isolation Forest (max_samples=4096: {sens('max_samples=4096','Isolation Forest'):.3f}) can beat it, but choosing those settings needs labels.</li>
<li>Dropping the duplicate rows lowers every score (ECOD {sens('drop 1,081 duplicate rows','ECOD'):.3f}) without changing the order.</li>
</ul>

<h2>Extra experiments</h2>
<p>A deployment-style split (train on day 1, test on day 2, absolute <code>Time</code> dropped) and a second public dataset, the ULB Fraud Detection Handbook simulation (train July, test August 2018, label-free features only).</p>
{h_table(["Detector", "Day 2 PR-AUC [95% CI]", "Day 2 recall @0.5%", "Dataset 2 PR-AUC", "Dataset 2 recall @1%"], extra_rows())}
<div class="call"><b>No universal winner.</b> On the simulated data the ranking flips: K-Means and LOF lead and ECOD / HBOS fall behind, likely because fraud there shows in combinations of features (an amount unusual for that customer) rather than in single-feature tails. Compromised-terminal fraud is invisible to all six detectors.</div>
<p>Recall in the top 1% by simulated fraud scenario:</p>
{h_table(["Detector", *scen_names], scen_rows())}

<h2 id="run">Run it</h2>
<pre>git clone {REPO_URL}.git
cd {REPO}
pip install -r requirements.txt
python scripts/02_repeated_splits.py   # data downloads automatically</pre>

<footer>Data: ULB Machine Learning Group credit-card fraud dataset (public GitHub mirror of Kaggle <code>mlg-ulb/creditcardfraud</code>) and the ULB Fraud Detection Handbook simulated data. Detectors from scikit-learn and PyOD. <a href="{REPO_URL}">Source code</a>.</footer>
</main></body></html>
"""
(docs / "index.html").write_text(page)
print("wrote README.md and docs/index.html")
