# Freight Rate Prediction

Predicts `posted_rate` (USD) for a load. Forward-in-time validation on `data/train_test.csv`;
final predictions for `data/validation.csv` (Nov-Dec 2025) and the fixed Lexington -> Fort Wayne December chart.

## Run

```bash
python -m pip install -r requirements.txt     # numpy, pandas, matplotlib, scikit-learn
python src/train.py                           # validation (~2 min) + final fit + predictions
python src/train.py --skip-cv                 # final fit + predictions only (~30 s)
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
python report/build_report.py                 # rebuilds report/Freight_Rate_Report.docx (needs python-docx)
```

Outputs: `validation_predictions.csv`, `data/december_chart_inputs.csv` (filled `predicted_rate`),
`validation_results.json` (all validation metrics), `scorer_results/candidate_december.png`.
Data files are expected in `data/` (`train_test.csv`, `validation.csv`, `december_chart_inputs.csv`,
`validation_predictions_template.csv`).

## Approach (short)

* **Target:** `log(posted_rate / distance)`; predicted rate = exp(.) x distance.
* **Cleaning:** negative weights -> abs (sign errors); missing weight -> median + flag; missing `market_index` -> that day's
  mean; 536 training rows (1.1%) with $/mile outside 0.8-6.0 dropped from *training only*.
* **Model (`src/model.py`):** two-stage / backfitted. Gradient-boosted trees learn the load itself (lane geometry,
  equipment, weight, quote_signal); a linear Huber term on the daily market index + time trend carries the market level,
  because trees cannot extrapolate to unseen dates. 5-seed average.
* **No city IDs as features** -> generalises to the 8 cities that only appear in validation (12% of rows).
* **Validation:** three forward-in-time splits plus an unseen-city check. See `report/Freight_Rate_Report.docx`.
* `market_index` / `quote_signal` daily means use validation.csv *features* (never labels), which are available at prediction time.
