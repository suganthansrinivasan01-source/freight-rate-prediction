"""Builds report/Freight_Rate_Report.docx from validation_results.json and the scorer chart."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from docx import Document
from docx.shared import Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
R = json.loads((ROOT / "validation_results.json").read_text())
FOLDS = [k for k in R if k[:2] in ("A:", "B:", "C:")]
MODELS = list(R[FOLDS[0]].keys())
SHORT = {MODELS[0]: "Baseline", MODELS[1]: "Ridge", MODELS[2]: "GBM (no market term)", MODELS[3]: "Two-stage (final)"}

# --- figure: MAPE by model/fold -------------------------------------------------
fig, ax = plt.subplots(figsize=(7.5, 3.2), dpi=200)
w = 0.2
cols = ["#9DAFB3", "#C9D6D8", "#5E9AA5", "#064A56"]
for i, m in enumerate(MODELS):
    ax.bar(np.arange(3) + i * w, [R[f]["all_rows"]["MedAPE%"] if False else R[f][m]["all_rows"]["MedAPE%"] for f in FOLDS],
           w, label=SHORT[m], color=cols[i])
ax.set_xticks(np.arange(3) + 1.5 * w)
ax.set_xticklabels(["Test Jul-Aug", "Test Aug-Oct", "Test Sep-Oct"])
ax.set_ylabel("Median abs. % error"); ax.legend(frameon=False, fontsize=8, ncol=2)
ax.spines[["top", "right"]].set_visible(False); ax.grid(axis="y", color="#D9E2E4")
fig.tight_layout(); fig.savefig(ROOT / "report" / "cv_medape.png"); plt.close(fig)

d = Document()
st = d.styles["Normal"]; st.font.name = "Calibri"; st.font.size = Pt(10.5)

def table(rows, header, widths=None):
    t = d.add_table(rows=1, cols=len(header)); t.style = "Light Grid Accent 1"
    for i, h in enumerate(header):
        t.rows[0].cells[i].text = h
        for p in t.rows[0].cells[i].paragraphs:
            for r in p.runs: r.bold = True; r.font.size = Pt(9)
    for row in rows:
        c = t.add_row().cells
        for i, v in enumerate(row):
            c[i].text = str(v)
            for p in c[i].paragraphs:
                for r in p.runs: r.font.size = Pt(9)
    d.add_paragraph()

d.add_heading("Freight Rate Prediction - Validation Report", 0)
d.add_paragraph("Candidate: Suganthan  |  Task: predict posted_rate (USD) for Nov-Dec 2025 loads from Jan-Oct 2025 history.")

d.add_heading("1. Summary", 1)
c = R[FOLDS[2]][MODELS[3]]["all_rows"]; b = R[FOLDS[2]][MODELS[0]]["all_rows"]
d.add_paragraph(
    f"The final model is a two-stage model: gradient-boosted trees for load-level effects (lane geometry, equipment, weight, "
    f"quote_signal) plus a linear market-level term (daily market index + time trend) so that the rate level can follow the "
    f"market into months the model has never seen. On the most validation-like split (train Jan-Aug, test Sep-Oct) it reaches "
    f"MAE ${c['MAE']:.0f} / MAPE {c['MAPE%']:.1f}% / median APE {c['MedAPE%']:.1f}%, versus MAE ${b['MAE']:.0f} / MAPE "
    f"{b['MAPE%']:.1f}% / median APE {b['MedAPE%']:.1f}% for a median-$/mile baseline. The headline errors include ~1% of rows with "
    f"implausible rates that no model can predict (see section 3).")

d.add_heading("2. Data split approach", 1)
d.add_paragraph(
    "train_test.csv covers 2025-01-01 to 2025-10-31; validation.csv is 2025-11-01 to 2025-12-31, i.e. strictly in the future. "
    "A random split would leak same-day market conditions across train and test and badly overstate accuracy, so every validation "
    "fold is forward in time (train on the past, score the following months):")
table([["A", "Jan-Jun", "Jul-Aug", "Tests extrapolating the market level while the market index was falling"],
       ["B", "Jan-Jul", "Aug-Oct", "3-month horizon, similar to the 2-month validation window"],
       ["C", "Jan-Aug", "Sep-Oct", "Same 2-month horizon as the real task; primary selection split"]],
      ["Fold", "Train", "Test", "Purpose"])
u = R["unseen_city_forward"]
d.add_paragraph(
    f"Unseen cities: 12% of validation loads touch a city never seen in training (Allentown, Charlotte, Chicago, Jackson, Knoxville, "
    f"Laredo, Norfolk, San Diego). I therefore ran a fourth check: hold out 8 cities (" + ", ".join(u["held_out_cities"]) +
    f") from training Jan-Aug and test on Sep-Oct loads touching them ({u['rows']:,} rows). For this reason the model uses coordinates and "
    "distance geometry rather than city IDs.")

d.add_heading("3. Data quality findings and handling", 1)
table([
    ["weight", "300 missing (0.6%); 292 negative values whose magnitude and $/mile match the positive distribution", "abs(); missing -> median + flag"],
    ["weight", "Hard cap at +/-47,500 (1,204 rows)", "capped flag"],
    ["market_index", "374 missing (0.8%); noisy at row level but very consistent within a day", "fill with that day's mean"],
    ["posted_rate", "~1.1% of rows (536) have $/mile > 6 or < 0.8 (up to $14/mile) unrelated to any feature", "dropped from training only; still scored in validation"],
    ["distance", "Floored at 70 mi; a few validation rows have distance >> great-circle (bad coordinates)", "flag + circuity feature, clipped"],
    ["Duplicates / IDs", "None found", "-"],
    ["Drift", "market_index moves 0.68 -> 1.47 within train, then back to ~0.93 in Nov-Dec. Daily market-level residual correlates 0.69 with it", "explicit market term (section 4)"],
], ["Field", "Finding", "Handling"])

d.add_heading("4. Model", 1)
d.add_paragraph("Target: log(posted_rate / distance), prediction = exp(.) x distance, which removes the dominant distance effect "
                "(corr 0.91 with rate) and makes errors proportional.")
for t in [
    "Why not a plain gradient-boosted model: trees cannot extrapolate. Market index in Nov-Dec (~0.93) sits at the low end of what the tree saw in the latest months, and the rate level has a slow upward drift. A tree model assigns whatever the nearest training regime did.",
    "Two-stage backfit: log rpm = GBM(load features) + Huber-linear(daily market index, time). Stages are alternated 2-3 times so each is estimated net of the other.",
    "Features given to the trees: log distance, great-circle distance, circuity, 70-mile floor flag, pickup/delivery lat-lon and deltas, equipment, weight, quote_signal. Time and market index are deliberately kept out of the trees.",
    "Robust loss (absolute error on log scale) so the ~1% extreme-rate rows do not distort the fit; final prediction is a 5-seed average.",
    "Daily mean of market_index / quote_signal is computed across all loads of that date from the feature columns of train_test and validation (no labels) - a legitimate signal for any date that has loads in the feed.",
]:
    d.add_paragraph(t, style="List Bullet")

d.add_heading("5. Validation results", 1)
rows = []
for f in FOLDS:
    for m in MODELS:
        a = R[f][m]["all_rows"]; e = R[f][m]["excl_outlier_rows"]
        rows.append([f[0], SHORT[m], f"{a['MAE']:.0f}", f"{a['RMSE']:.0f}", f"{a['MAPE%']:.2f}", f"{a['MedAPE%']:.2f}", f"{e['MAE']:.0f}", f"{e['MAPE%']:.2f}"])
table(rows, ["Fold", "Model", "MAE $", "RMSE $", "MAPE %", "MedAPE %", "MAE $ excl. bad rows", "MAPE % excl. bad rows"])
d.add_picture(str(ROOT / "report" / "cv_medape.png"), width=Inches(6.2))
d.add_paragraph("Unseen-city check (Sep-Oct loads touching 8 held-out cities):")
table([[SHORT[m] if m in SHORT else m, f"{u[m]['MAE']:.0f}", f"{u[m]['MAPE%']:.2f}", f"{u[m]['MedAPE%']:.2f}"]
       for m in MODELS[2:] if m in u], ["Model", "MAE $", "MAPE %", "MedAPE %"])
d.add_paragraph(
    "Reading the results: the two-stage model wins in every fold on median error and in every fold on MAE/MAPE against the tree-only model; "
    "the gain is largest on B and C, where the market moved away from the training regime. Fold A is the hardest (market index falls "
    "from ~1.20 in July to ~0.98 in August, after the Jun peak) and the model is only modestly better than the baseline on MAE there - that is the realistic "
    "downside case. Ridge is worse than the baseline on B and C, which shows a naive linear model on raw date-dependent signals extrapolates badly. "
    "Mean errors are much larger than median errors because of the unpredictable extreme-rate rows (RMSE of ~$630 falls to ~$225-285 once they are excluded).")

d.add_heading("6. December chart (Lexington -> Fort Wayne, 360 mi, Dry Van, 32,000 lb)", 1)
d.add_picture(str(ROOT / "scorer_results" / "candidate_december.png"), width=Inches(6.4))
d.add_paragraph(
    "Predicted rate stays in a narrow $803-$820 band (~$2.25/mile), consistent with January's level when the market index was last this low "
    "(~$790-$805 for comparable Dry Van loads) plus the upward drift, and below the Oct median of ~$841 as the market index is lower. "
    "The ~weekly wave of about +/-$8 (+/-1%) is driven by the day-to-day average of quote_signal; it improved out-of-time validation but it is a "
    "small, low-confidence effect and should not be read as a real weekly pattern. Nothing in the history supports a holiday-specific effect "
    "(no December data exists), so none is modelled.")

d.add_heading("7. Limitations and next steps", 1)
for t in [
    "The market level is learned from only ~10 months with one boom-bust cycle; the market-index coefficient is therefore uncertain. A longer history would allow a proper seasonal term.",
    "Rows with implausible rates (~1%) dominate RMSE; if the business wants to flag them, an anomaly check on quotes is a better tool than a rate model.",
    "Validation features are used for daily aggregates. In true production this requires the day's loads to be in the feed before pricing; if not, use a lagged aggregate (a 7-day lag costs little: the market-level signal has 0.69 correlation at lag 0 and 0.69 at lag 7).",
    "With more time: quantile predictions (price ranges), lane-level effects with shrinkage, and a hierarchical treatment of equipment x season.",
]:
    d.add_paragraph(t, style="List Bullet")
d.add_heading("Reproducibility", 1)
d.add_paragraph("Code: GitHub repository (see README). Run: python src/train.py; python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv. Fixed seeds throughout.")
d.save(ROOT / "report" / "Freight_Rate_Report.docx")
print("saved")
