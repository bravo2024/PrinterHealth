# PrinterHealth

A small time-series project that forecasts a printer's sensor reading (thermal drift on a print head, in this build) a few steps ahead and flags when the forecast is heading toward an alert threshold. It does **not** predict "time to failure" or a failure probability — that would need a survival/competing-risks model, and this is a plain regression forecast being used as a proxy for one. Worth being upfront about that distinction because it changes how you'd actually act on the output.

## The data

Two sources, picked in the Streamlit sidebar:

- **NAB Ambient Temperature — System Failure** (`src/data.py::fetch_ambient_temp`) — real hourly readings pulled live from the [Numenta Anomaly Benchmark](https://github.com/numenta/NAB) repo on GitHub (Ahmad et al., 2017). This is the default, but it needs internet access at runtime; there's no local cache, so if the fetch fails the app silently falls back to synthetic data.
- **Synthetic** (`make_synthetic`) — a generated series (trend + weekly/yearly sine terms + noise, `n=730`) used as an offline fallback and for `train.py`/tests, so the pipeline never depends on network access to run.

## Model

Ridge regression (closed-form, via SVD — see `src/core.py`) on lag features `[1, 2, 3, 7, 14, 28]` plus sin/cos encodings for daily and weekly position. Features get standardized before fitting because the lag values and calendar features live on completely different scales (readings in the tens, calendar features in [-1, 1]) and an un-standardized L2 penalty would shrink them unevenly.

Evaluation is a chronological 80/20 split with a 28-step gap between train and test (equal to the longest lag) so no test-window information leaks into the training features through the lag terms. Metrics from `train.py` on the synthetic fallback series:

| n_train | n_test | RMSE | MAE | SMAPE |
|---|---|---|---|---|
| 533 | 141 | 1.15 | 0.94 | 3.31% |

(These come straight out of `models/metrics.json` after running `train.py` — re-run it and they'll regenerate. On the live NAB dataset the numbers will differ since it's a different, noisier series with an actual failure event in it.)

SMAPE is the headline metric rather than MAPE because the series occasionally sits near zero and MAPE blows up there.

## The dashboard

`app.py` is a five-tab Streamlit app, not just a forecast plot:

1. **Data Explorer** — raw series, rolling mean/std, skewness/kurtosis, histogram.
2. **Stationarity & ACF** — Augmented Dickey-Fuller test plus ACF/PACF with a Box-Jenkins cheat-sheet.
3. **Decomposition** — additive seasonal decomposition, seasonal/trend strength (Wang, Smith & Hyndman 2006), and an FFT periodogram to find dominant cycle lengths.
4. **Walk-Forward CV** — expanding-window cross-validation (proper time-series CV, not shuffled k-fold) plus a Ljung-Box test on the walk-forward residuals to check they're actually white noise.
5. **Forecast** — the recursive multi-step forecast with a 90% bootstrap prediction interval (resampling walk-forward residuals, not a Gaussian assumption), an alert-crossing check, and a CSV download.

The alert rule itself is deliberately simple: current median × (1 + threshold%). It's a baseline, not a tuned anomaly detector — no attempt at contextual or seasonal-adjusted thresholds yet.

## Known limitations

- Forecasts the raw sensor value, not failure probability — see the opening paragraph.
- The alert threshold is a fixed percentage over the median; it doesn't adapt to the strength of seasonality or trend, both of which the app itself measures and displays but doesn't feed back into the alerting logic.
- Recursive multi-step forecasting means each step conditions on the model's own previous prediction, so error compounds with horizon — visible in the "horizon decay" plot in the Forecast tab, but not corrected for.
- NAB fetch has no retry/backoff and no offline cache, so a flaky connection just silently degrades to synthetic data with no user-facing warning beyond the dataset label.

## Running it

```bash
pip install -r requirements.txt
python train.py        # trains + evaluates on synthetic data, writes models/model.pkl + models/metrics.json
pytest -q
streamlit run app.py    # interactive dashboard, defaults to live NAB data
```

## Layout

```
src/
  core.py       Ridge regression, standardizer, and the metric functions (rmse/mae/smape/mape), pure NumPy
  data.py       NAB fetch, synthetic generator, real-CSV loader
  model.py      feature engineering (lags + cyclic encoding) and the fit/evaluate pipeline
  evaluate.py   metrics persistence + console report
  persist.py    model save/load (pickle)
train.py        CLI training entry point
app.py          Streamlit dashboard
```
