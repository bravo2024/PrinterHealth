"""app.py – PrinterHealth: comprehensive sensor monitoring & predictive maintenance dashboard."""
from __future__ import annotations
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from scipy import stats

from src.data import fetch_ambient_temp, make_synthetic
from src.model import fit_and_evaluate, forecast_next

st.set_page_config(page_title="PrinterHealth | Predictive Maintenance",
                   layout="wide", page_icon="🖨")

# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙ Configuration")
    data_source = st.radio("Dataset",
        ["NAB Ambient Temperature — Failure (live)", "Synthetic (demo)"], index=0)
    horizon = st.slider("Forecast horizon (hours)", 12, 120, 48, step=12)
    threshold_pct = st.slider("Alert threshold (% above baseline)", 5, 50, 20, step=5)
    season_period = st.slider("Seasonal period (hours)", 6, 48, 24, step=1)
    n_folds = st.slider("Walk-forward folds", 3, 8, 5, step=1)
    st.divider()
    st.caption("Ahmad et al. (2017) — NAB Ambient Temperature System Failure (hourly).")
    st.code("streamlit run app.py", language="bash")

# ── Load data ──────────────────────────────────────────────────────────────────
@st.cache_data(show_spinner="Fetching ambient temperature data...")
def _load(source: str):
    if "NAB" in source:
        try:
            r = fetch_ambient_temp()
            return r["series"], r["source"], "Temperature (°F)", "hours"
        except Exception:
            pass
    s = make_synthetic()
    return s["series"], "Synthetic sensor series", "Sensor reading", "steps"

series, source_label, y_label, freq_label = _load(data_source)
series_key = tuple(float(x) for x in series)

# ── Train & helpers ────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Training ridge model...")
def _train(key: tuple):
    return fit_and_evaluate({"series": np.asarray(key, float)})

@st.cache_data(show_spinner="Computing test residuals...")
def _residuals(key: tuple, n: int = 80):
    s = np.asarray(key, float)
    if len(s) < 35:
        return np.zeros(1)
    m, _ = fit_and_evaluate({"series": s})
    start = max(29, len(s) - n)
    out = []
    for t in range(start, len(s)):
        try:
            out.append(float(s[t]) - forecast_next(m, list(s[:t]), step_index=t))
        except Exception:
            pass
    return np.asarray(out) if out else np.zeros(1)

@st.cache_data(show_spinner="Generating forecast...")
def _forecast(key: tuple, h: int):
    m, _ = fit_and_evaluate({"series": np.asarray(key, float)})
    tail = list(np.asarray(key, float))
    out = []
    for _ in range(h):
        v = forecast_next(m, tail, step_index=len(tail))
        out.append(v)
        tail.append(v)
    return np.asarray(out)

model, metrics = _train(series_key)
walk_resid = _residuals(series_key)
preds = _forecast(series_key, horizon)

# ── Alert logic ────────────────────────────────────────────────────────────────
baseline = float(np.median(series))
alert_level = baseline * (1 + threshold_pct / 100)
current_val = float(series[-1])

# ── Header ─────────────────────────────────────────────────────────────────────
st.title("🖨 PrinterHealth")
st.caption(f"{source_label}  |  {len(series):,} observations  |  frequency: {freq_label}")
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Observations", f"{len(series):,}")
c2.metric("Current", f"{current_val:.2f}", delta=f"{current_val - baseline:+.2f} vs median")
c3.metric("RMSE", f"{metrics['rmse']:.4f}")
c4.metric("SMAPE", f"{metrics['smape_pct']:.2f}%")
c5.metric("Status", "⚠ ALERT" if current_val >= alert_level else "✓ OK",
          delta="Above threshold" if current_val >= alert_level else "Normal range",
          delta_color="inverse")
if np.any(preds >= alert_level):
    st.error(f"Forecast crosses alert threshold ({alert_level:.2f}) within {horizon} {freq_label}.")

# ── Tabs ───────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 Data Explorer", "📐 Stationarity & ACF",
    "🌀 Decomposition", "🔄 Walk-Forward CV", "🔮 Forecast"])

# ════════════════════════════════════════════════════════════════════════════════
# TAB 1 — Data Explorer
# ════════════════════════════════════════════════════════════════════════════════
with tab1:
    st.subheader("Raw Series & Descriptive Statistics")

    win = min(24, max(4, len(series) // 8))
    rm = np.convolve(series, np.ones(win) / win, mode="valid")
    rs = np.array([series[i:i + win].std(ddof=1) for i in range(len(series) - win + 1)])
    xr = np.arange(win - 1, len(series))

    fig, axes = plt.subplots(2, 1, figsize=(13, 5), sharex=True)
    axes[0].plot(series, color="#1d4ed8", lw=0.6, alpha=0.8, label="Raw")
    axes[0].plot(xr, rm, color="#dc2626", lw=1.5, label=f"{win}-pt rolling mean")
    axes[0].axhline(alert_level, color="#f59e0b", lw=1.0, ls="-.", label=f"Alert ({alert_level:.1f})")
    axes[0].set_ylabel(y_label); axes[0].legend(fontsize=8)
    axes[0].set_title("Sensor readings with rolling mean")
    axes[1].plot(xr, rs, color="#7c3aed", lw=1.2, label=f"{win}-pt rolling std (ddof=1)")
    axes[1].set_xlabel(f"Time ({freq_label})"); axes[1].set_ylabel("Std dev"); axes[1].legend(fontsize=8)
    axes[1].set_title("Rolling standard deviation — sustained increase signals degradation")
    fig.tight_layout(); st.pyplot(fig, use_container_width=True)

    col_s, col_h = st.columns(2)
    with col_s:
        st.markdown("**Descriptive Statistics**")
        sk = float(stats.skew(series)); ku = float(stats.kurtosis(series))
        cv = series.std(ddof=1) / abs(series.mean()) * 100 if series.mean() != 0 else float("nan")
        st.dataframe(pd.DataFrame({
            "Statistic": ["N", "Mean", "Median", "Std (σ, ddof=1)", "Min", "Max",
                          "Skewness", "Excess Kurtosis", "CV (%)"],
            "Value": [f"{len(series):,}", f"{series.mean():.4f}", f"{np.median(series):.4f}",
                      f"{series.std(ddof=1):.4f}", f"{series.min():.4f}", f"{series.max():.4f}",
                      f"{sk:.4f}", f"{ku:.4f}", f"{cv:.2f}%"]
        }), use_container_width=True, hide_index=True)
        st.markdown("""
**Skewness > 0** → right-skewed (occasional high spikes above normal).
**Excess kurtosis > 0** → heavier tails than Gaussian (leptokurtic).
**CV = σ/|μ| × 100** — relative variability; higher CV → noisier signal.
**Bessel's correction** (ddof=1) gives unbiased sample variance estimator.
""")
    with col_h:
        st.markdown("**Distribution Histogram**")
        fig_h, ax_h = plt.subplots(figsize=(6, 4))
        ax_h.hist(series, bins=50, color="#1d4ed8", alpha=0.7, edgecolor="white")
        ax_h.axvline(series.mean(), color="#dc2626", ls="--", lw=1.5, label=f"Mean={series.mean():.2f}")
        ax_h.axvline(np.median(series), color="#f59e0b", ls="--", lw=1.5, label=f"Median={np.median(series):.2f}")
        ax_h.axvline(alert_level, color="#7c3aed", ls="-.", lw=1.5, label=f"Alert={alert_level:.2f}")
        ax_h.set_xlabel(y_label); ax_h.set_ylabel("Count"); ax_h.legend(fontsize=8)
        fig_h.tight_layout(); st.pyplot(fig_h, use_container_width=True)

# ════════════════════════════════════════════════════════════════════════════════
# TAB 2 — Stationarity & ACF/PACF
# ════════════════════════════════════════════════════════════════════════════════
with tab2:
    st.subheader("Stationarity Test & Autocorrelation Structure")

    try:
        from statsmodels.tsa.stattools import adfuller, acf as sm_acf, pacf as sm_pacf
        adf = adfuller(series, autolag="AIC")
        adf_stat, adf_p, adf_lag, adf_n, adf_crit = adf[0], adf[1], adf[2], adf[3], adf[4]
        sm_ok = True
    except Exception as exc:
        st.error(f"statsmodels unavailable: {exc}"); sm_ok = False

    if sm_ok:
        st.markdown("#### Augmented Dickey-Fuller (ADF) Unit Root Test")
        st.latex(r"\Delta y_t = \alpha + \beta t + \gamma y_{t-1} + \sum_{i=1}^{k}\delta_i\,\Delta y_{t-i} + \varepsilon_t")
        st.markdown(r"""
**H₀**: γ = 0 (unit root exists → series is **non-stationary**)
**H₁**: γ < 0 (no unit root → series is **stationary**)
Reject H₀ when ADF statistic < MacKinnon (1994) critical value.
Lag length *k* selected by AIC to remove serial correlation from residuals.
""")
        col1, col2 = st.columns(2)
        with col1:
            verdict = "✅ Stationary — reject H₀" if adf_p < 0.05 else "❌ Non-stationary — fail to reject H₀"
            st.dataframe(pd.DataFrame({
                "Metric": ["ADF Statistic", "p-value", "Lags used (AIC)", "Obs in test", "Verdict"],
                "Value": [f"{adf_stat:.4f}", f"{adf_p:.6f}", str(adf_lag), str(adf_n), verdict]
            }), use_container_width=True, hide_index=True)
        with col2:
            st.dataframe(pd.DataFrame({
                "Confidence": ["1% (MacKinnon)", "5% (MacKinnon)", "10% (MacKinnon)"],
                "Critical Value": [f"{adf_crit['1%']:.4f}", f"{adf_crit['5%']:.4f}", f"{adf_crit['10%']:.4f}"],
                "ADF < CV?": ["✅ Reject H₀" if adf_stat < adf_crit[k] else "❌ No" for k in ["1%", "5%", "10%"]]
            }), use_container_width=True, hide_index=True)

        st.markdown("---")
        st.markdown("#### ACF & PACF — Autocorrelation Structure")
        st.markdown(r"""
**ACF(k)** = Corr(yₜ, yₜ₋ₖ) — total linear dependence at lag k (includes indirect paths).
**PACF(k)** — correlation at lag k *after removing* intermediate lags 1…k-1.
Confidence bands: **±1.96/√n** (Bartlett, asymptotically correct under H₀: all ρₖ = 0).
Red bars cross the band → statistically significant at α = 0.05.
""")
        nlags = min(48, len(series) // 4)
        acf_v = sm_acf(series, nlags=nlags, fft=True)
        pacf_v = sm_pacf(series, nlags=nlags, method="ywm")
        conf = 1.96 / np.sqrt(len(series))
        lx = np.arange(len(acf_v))

        fig_a, ax_a = plt.subplots(1, 2, figsize=(14, 4))
        for ax, vals, title, ylabel in [
            (ax_a[0], acf_v, "ACF — total autocorrelation (slow decay → non-stationary)", "ACF"),
            (ax_a[1], pacf_v, "PACF — Box-Jenkins AR order selection", "PACF"),
        ]:
            colors = ["#dc2626" if abs(v) > conf else "#93c5fd" for v in vals]
            ax.bar(lx, vals, color=colors, width=0.6)
            ax.axhline(conf, ls="--", color="gray", lw=0.8, label=f"±1.96/√n = ±{conf:.3f}")
            ax.axhline(-conf, ls="--", color="gray", lw=0.8)
            ax.axhline(0, color="black", lw=0.5)
            ax.set_xlabel("Lag"); ax.set_ylabel(ylabel); ax.set_title(title); ax.legend(fontsize=7)
        fig_a.tight_layout(); st.pyplot(fig_a, use_container_width=True)

        st.markdown("""
**Box-Jenkins Model Identification Rules:**

| ACF pattern | PACF pattern | Suggested model |
|---|---|---|
| Cuts off at lag q | Tails off gradually | MA(q) |
| Tails off gradually | Cuts off at lag p | AR(p) |
| Both tail off | Both tail off | ARMA(p, q) |
| Slow geometric decay | — | Difference once → ARIMA(p,1,q) |
| Spikes at s, 2s, 3s | Spikes at s, 2s | Seasonal SARIMA(P,D,Q)ₛ |

*Our lag-feature ridge model implicitly captures AR structure up to lag 28.*
""")

# ════════════════════════════════════════════════════════════════════════════════
# TAB 3 — Seasonal Decomposition
# ════════════════════════════════════════════════════════════════════════════════
with tab3:
    st.subheader("Seasonal Decomposition & Frequency Analysis")
    st.markdown(r"""
**Classical additive decomposition:**  $y_t = T_t + S_t + R_t$

- **T** (trend): estimated by centred moving average of width = *period*
- **S** (seasonal): average deviation from trend within each cycle
- **R** (residual): $y_t - T_t - S_t$ — unexplained variation

Additive model appropriate when seasonal amplitude is roughly constant over time.
""")

    if len(series) < 2 * season_period + 1:
        st.warning(f"Series too short for period={season_period}. Need ≥ {2 * season_period + 1} obs.")
    else:
        try:
            from statsmodels.tsa.seasonal import seasonal_decompose
            dec = seasonal_decompose(series, model="additive", period=season_period,
                                     extrapolate_trend="freq")
            T, S, R = dec.trend, dec.seasonal, dec.resid

            var_r = np.nanvar(R)
            fs = max(0.0, 1 - var_r / np.nanvar(S + R)) if np.nanvar(S + R) > 0 else 0.0
            ft = max(0.0, 1 - var_r / np.nanvar(T + R)) if np.nanvar(T + R) > 0 else 0.0

            fig_d, axd = plt.subplots(4, 1, figsize=(13, 9), sharex=True)
            for ax, vals, lbl, col, lw in [
                (axd[0], series, "Observed", "#1d4ed8", 0.7),
                (axd[1], T, "Trend (T)", "#dc2626", 1.5),
                (axd[2], S, f"Seasonal (S, period={season_period})", "#16a34a", 1.0),
                (axd[3], R, "Residual (R)", "#7c3aed", 0.7),
            ]:
                ax.plot(vals, color=col, lw=lw); ax.set_ylabel(lbl)
                if lbl != "Observed":
                    ax.axhline(0, color="gray", lw=0.5, ls="--")
                ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
            axd[3].set_xlabel(f"Time ({freq_label})")
            fig_d.suptitle(f"Additive Decomposition (period={season_period})", y=1.01)
            fig_d.tight_layout(); st.pyplot(fig_d, use_container_width=True)

            mc1, mc2 = st.columns(2)
            mc1.metric("Seasonality Strength Fₛ", f"{fs:.4f}",
                       help="1 - Var(R)/Var(S+R). > 0.64 = strong seasonality (Wang et al. 2006)")
            mc2.metric("Trend Strength F_T", f"{ft:.4f}",
                       help="1 - Var(R)/Var(T+R). > 0.64 = strong trend")
            st.markdown("> **Wang, Smith & Hyndman (2006):** Fₛ > 0.64 and F_T > 0.64 indicate strong components.")
        except Exception as exc:
            st.error(f"Decomposition failed: {exc}")

        st.markdown("---")
        st.markdown("#### Periodogram — Power Spectral Density via FFT")
        st.markdown(r"""
$$I(\omega_j) = \frac{1}{n}\left|\sum_{t=0}^{n-1} y_t\, e^{-2\pi i\, \omega_j t}\right|^2$$

Peaks identify dominant cycle lengths. Period = 1 / frequency. Log-scale x-axis shows short and long cycles.
""")
        fv = np.fft.rfft(series - series.mean())
        fr = np.fft.rfftfreq(len(series))[1:]
        pw = (np.abs(fv) ** 2)[1:]
        per = 1.0 / fr

        fig_fft, ax_fft = plt.subplots(figsize=(13, 3))
        ax_fft.plot(per, pw, color="#1d4ed8", lw=0.8)
        ax_fft.set_xscale("log")
        ax_fft.set_xlabel(f"Period ({freq_label}/cycle) — log scale")
        ax_fft.set_ylabel("Power"); ax_fft.set_title("Periodogram — peaks indicate dominant seasonal periods")
        top_idx = np.argsort(pw)[-5:][::-1]
        for i in top_idx:
            ax_fft.axvline(per[i], color="#dc2626", lw=1.0, ls="--", alpha=0.6)
            ax_fft.text(per[i], pw[i] * 0.85, f" T≈{per[i]:.1f}", fontsize=7, color="#dc2626")
        fig_fft.tight_layout(); st.pyplot(fig_fft, use_container_width=True)

        st.dataframe(
            pd.DataFrame([(f"{per[i]:.1f} {freq_label}", f"{pw[i]:.3e}") for i in top_idx[:5]],
                         columns=["Dominant Period", "Power"]),
            use_container_width=True, hide_index=True)

# ════════════════════════════════════════════════════════════════════════════════
# TAB 4 — Walk-Forward CV
# ════════════════════════════════════════════════════════════════════════════════
with tab4:
    st.subheader("Walk-Forward (Expanding-Window) Cross-Validation")
    st.markdown(r"""
**Why walk-forward?** Standard k-fold shuffles data — destroying temporal order and causing **data leakage**
(future data in training set). Walk-forward CV trains on all data up to time *t* and tests on *t+1..t+h*.
""")
    st.latex(r"\text{RMSE}_{\text{fold}} = \sqrt{\frac{1}{n_{\text{test}}}\sum_t(\hat{y}_t - y_t)^2}")
    st.latex(r"\text{SMAPE} = \frac{200}{n}\sum_t\frac{|y_t - \hat{y}_t|}{|y_t|+|\hat{y}_t|}")
    st.markdown(r"""**Lag leakage prevention:** gap = max(lags) = 28 steps between train and test boundary.""")

    min_size = max(100, 29 * 3)
    if len(series) < min_size + 20:
        st.warning(f"Series too short for walk-forward CV (need ≥ {min_size + 20} obs).")
    else:
        with st.spinner("Running expanding-window cross-validation…"):
            incr = max(1, (len(series) - min_size) // n_folds)
            rows = []
            for fold in range(n_folds):
                fe = min(len(series), min_size + (fold + 1) * incr)
                try:
                    _, fm = fit_and_evaluate({"series": series[:fe]})
                    rows.append({
                        "Fold": fold + 1, "Train size": fe,
                        "RMSE": round(fm["rmse"], 4),
                        "MAE": round(fm.get("mae", float("nan")), 4),
                        "SMAPE (%)": round(fm["smape_pct"], 4),
                    })
                except Exception:
                    rows.append({"Fold": fold + 1, "Train size": fe,
                                 "RMSE": float("nan"), "MAE": float("nan"), "SMAPE (%)": float("nan")})

        fold_df = pd.DataFrame(rows)
        st.dataframe(fold_df, use_container_width=True, hide_index=True)

        fig_wf, axw = plt.subplots(1, 2, figsize=(12, 4))
        fols = fold_df["Fold"]
        axw[0].bar(fols, fold_df["RMSE"], color="#1d4ed8", alpha=0.8)
        axw[0].set_xlabel("Fold"); axw[0].set_ylabel("RMSE")
        axw[0].set_title("RMSE by fold (expanding window)"); axw[0].set_xticks(fols)
        axw[1].bar(fols, fold_df["SMAPE (%)"], color="#dc2626", alpha=0.8)
        axw[1].set_xlabel("Fold"); axw[1].set_ylabel("SMAPE (%)")
        axw[1].set_title("SMAPE by fold"); axw[1].set_xticks(fols)
        fig_wf.tight_layout(); st.pyplot(fig_wf, use_container_width=True)

        st.markdown("---")
        st.markdown("#### Ljung-Box Q-Test — Residual White Noise Check")
        st.markdown(r"""
Tests **H₀**: all autocorrelations ρ₁ … ρₘ = 0 (residuals are white noise).

$$Q_m = n(n+2)\sum_{k=1}^{m}\frac{\hat{\rho}_k^2}{n-k} \;\overset{H_0}{\sim}\; \chi^2(m)$$

**p < 0.05** → residual autocorrelation remains → model is mis-specified (needs more lags or ARMA errors).
""")
        if len(walk_resid) > 10:
            try:
                from statsmodels.stats.diagnostic import acorr_ljungbox
                lb = acorr_ljungbox(walk_resid, lags=[10, 20, 30], return_df=True)
                lb.index = [10, 20, 30]; lb.columns = ["Q-statistic", "p-value"]
                st.dataframe(lb.round(4), use_container_width=True)
                if (lb["p-value"] < 0.05).any():
                    st.warning("p < 0.05 at some lags → autocorrelated residuals; consider adding lags.")
                else:
                    st.success("All p ≥ 0.05 → residuals consistent with white noise. ✓")
            except Exception as exc:
                st.error(f"Ljung-Box failed: {exc}")
        else:
            st.info("Too few residuals for Ljung-Box (< 10). Run with more data.")

        st.markdown("---")
        st.markdown("#### Residual Diagnostics")
        if len(walk_resid) > 5:
            fig_r, axr = plt.subplots(1, 2, figsize=(12, 4))
            axr[0].hist(walk_resid, bins=min(30, max(5, len(walk_resid) // 3)),
                        color="#7c3aed", alpha=0.7, edgecolor="white")
            axr[0].axvline(0, color="black", lw=1.0, ls="--", label="Zero")
            mn = walk_resid.mean()
            axr[0].axvline(mn, color="#dc2626", lw=1.2, ls="--", label=f"Mean={mn:.4f}")
            axr[0].set_xlabel("Residual"); axr[0].set_ylabel("Count"); axr[0].legend(fontsize=8)
            axr[0].set_title("Residual distribution (centred at 0 = unbiased)")
            axr[1].scatter(np.arange(len(walk_resid)), walk_resid, s=8, color="#7c3aed", alpha=0.6)
            axr[1].axhline(0, color="black", lw=1.0, ls="--")
            axr[1].set_xlabel("Test index"); axr[1].set_ylabel("Residual")
            axr[1].set_title("Residuals vs time (no pattern = well-specified model)")
            fig_r.tight_layout(); st.pyplot(fig_r, use_container_width=True)

# ════════════════════════════════════════════════════════════════════════════════
# TAB 5 — Forecast
# ════════════════════════════════════════════════════════════════════════════════
with tab5:
    st.subheader(f"{horizon}-Step Forecast + Bootstrap Prediction Intervals (90%)")
    st.markdown(r"""
**Bootstrap prediction interval construction:**
1. Collect walk-forward 1-step-ahead residuals: $e_t = y_t - \hat{y}_t$
2. Draw *B = 500* independent samples of size *h* with replacement (signed residuals preserve bias)
3. Add each bootstrap residual path to the point forecast
4. 90% PI = [5th, 95th] percentile of the 500 bootstrapped trajectories at each step

This is model-agnostic — no Gaussian assumption required.
""")

    rng = np.random.default_rng(42)
    resid_pool = walk_resid if len(walk_resid) >= 5 else rng.normal(0, metrics["rmse"], 200)
    n_boot = 500
    boot = rng.choice(resid_pool, size=(n_boot, horizon), replace=True)
    boot_preds = preds[np.newaxis, :] + boot
    lo90 = np.percentile(boot_preds, 5, axis=0)
    hi90 = np.percentile(boot_preds, 95, axis=0)

    hist_n = min(200, len(series))
    x_h = np.arange(len(series) - hist_n, len(series))
    x_f = np.arange(len(series), len(series) + horizon)

    fig_fc, ax_fc = plt.subplots(figsize=(13, 4))
    ax_fc.plot(x_h, series[-hist_n:], color="#1d4ed8", lw=1.2, label="Observed")
    ax_fc.plot(x_f, preds, color="#dc2626", lw=2.0, ls="--", label="Point forecast")
    ax_fc.fill_between(x_f, lo90, hi90, color="#dc2626", alpha=0.2, label="90% Bootstrap PI")
    ax_fc.axhline(alert_level, color="#f59e0b", lw=1.2, ls="-.",
                  label=f"Alert threshold ({alert_level:.2f})")
    ax_fc.axhline(baseline, color="gray", lw=0.8, ls=":", label=f"Baseline median ({baseline:.2f})")
    ax_fc.axvline(len(series) - 1, color="gray", lw=0.8, ls=":")
    ax_fc.set_xlabel(f"Time ({freq_label})"); ax_fc.set_ylabel(y_label)
    ax_fc.legend(loc="upper left", fontsize=8)
    ax_fc.set_title(f"Last {hist_n} observations + {horizon}-step forecast with 90% prediction interval")
    fig_fc.tight_layout(); st.pyplot(fig_fc, use_container_width=True)

    st.markdown("---")
    st.markdown("#### Horizon Decay — PI Width by Step Ahead")
    st.markdown("""
Multi-step recursive forecasts accumulate error: each step uses the previous *predicted* value
(not the true value) as input, so uncertainty compounds with horizon.
""")
    pi_width = hi90 - lo90
    fig_hd, ax_hd = plt.subplots(figsize=(10, 3))
    ax_hd.plot(np.arange(1, horizon + 1), pi_width, "o-", color="#7c3aed", ms=5)
    ax_hd.set_xlabel("Step ahead (h)"); ax_hd.set_ylabel("90% PI width")
    ax_hd.set_title("Forecast uncertainty grows with horizon (horizon decay)")
    ax_hd.grid(True, alpha=0.3)
    fig_hd.tight_layout(); st.pyplot(fig_hd, use_container_width=True)

    st.markdown("---")
    st.markdown("#### Maintenance Decision")
    above = np.where(preds >= alert_level)[0]
    if current_val >= alert_level:
        st.error(f"Current reading ({current_val:.2f}) already ≥ alert level ({alert_level:.2f}). Immediate inspection required.")
    elif len(above) > 0:
        st.warning(f"Forecast first exceeds alert at step +{above[0] + 1} ({above[0] + 1} {freq_label} from now).")
    else:
        st.success(f"No alert breach in the next {horizon} {freq_label}. Continue monitoring.")

    st.markdown("---")
    fc_df = pd.DataFrame({
        "Step": np.arange(1, horizon + 1),
        "Forecast": np.round(preds, 4),
        "Lower 90% PI": np.round(lo90, 4),
        "Upper 90% PI": np.round(hi90, 4),
        "Above Alert": preds >= alert_level,
    })
    st.dataframe(fc_df, use_container_width=True, hide_index=True)
    st.download_button("⬇ Download forecast CSV",
                       fc_df.to_csv(index=False).encode(),
                       "printerhealth_forecast.csv", "text/csv")

    st.markdown("---")
    st.markdown(f"""
**Model:** Ridge Regression on lag features
**Features:** lags [1, 2, 3, 7, 14, 28] + sin/cos cyclic encoding (daily period = {season_period} {freq_label})
**Split:** chronological 80/20 with gap = 28 steps (prevents lag-feature leakage)
**Ridge:** β = (X'X + αI)⁻¹ X'y — intercept excluded from L2 penalty
**Alert rule:** {freq_label} reading ≥ median × (1 + {threshold_pct}%) = **{alert_level:.4f}**
""")
    st.json({k: round(v, 4) if isinstance(v, float) else v for k, v in metrics.items()})
