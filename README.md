# Stock Price Forecasting — Classical vs. Deep Sequence Models

Forecasting Microsoft (MSFT) daily closing prices with four progressively more expressive models, evaluated on a common held-out window. The goal is a controlled comparison: how much does architectural complexity actually buy you on a noisy financial time series?

| # | Notebook | Model | Approach |
|---|----------|-------|----------|
| 1 | [`01_autoregressive_baseline.ipynb`](notebooks/01_autoregressive_baseline.ipynb) | AutoReg (statsmodels) | Log-difference + ADF/PACF lag selection |
| 2 | [`02_lstm_forecast.ipynb`](notebooks/02_lstm_forecast.ipynb) | Bidirectional LSTM | 30-day windows, iterative rollout |
| 3 | [`03_gru_forecast.ipynb`](notebooks/03_gru_forecast.ipynb) | Bidirectional GRU | Identical pipeline to (2), GRU cells |
| 4 | [`04_transformer_attention.ipynb`](notebooks/04_transformer_attention.ipynb) | Transformer encoder | Multi-head self-attention + MLP head |

## Results

**30-day iterative forecast** — each prediction is fed back as input to generate the next, so errors compound across the horizon. Mean absolute error in USD, against actual MSFT closes:

| Model | MAE (USD) ↓ | MSE |
|-------|-------------|-----|
| Bidirectional LSTM | 12.06 | — |
| Bidirectional GRU | 11.53 | — |
| **Transformer** | **10.77** | 147.50 |

The Transformer wins on the compounding-error task. Inspecting the forecast plots explains why: the LSTM produces a smooth, monotonically rising curve that drifts steadily above the true price, while the attention model tracks the direction changes more closely.

The Transformer was also scored on **direct (non-iterative) next-step** prediction over its test set: **RMSE 19.82**.

### On the AR baseline

The AR model is evaluated on a **7-day** holdout, not 30 days, so its numbers are *not* directly comparable to the table above:

- RMSLE 0.0218 · MSE 92.38 · MAE 7.47

Over a horizon that short, a well-specified linear model on log-differenced prices is a genuinely strong baseline — which is worth stating plainly rather than hiding. The deep models are solving the harder problem of a 30-day rollout.

### Stationarity

ADF test on the log-differenced series: **statistic −52.67, p ≈ 0.0**, far below the 1% critical value of −3.431. The differencing transform successfully produces a stationary series, which is what justifies the AR fit.

## Method notes

- **Windowing** — all deep models consume 30-day sliding windows of MinMax-scaled closing prices, built via a `windowed_dataset` helper (shuffle buffer 1000, batch size 32).
- **Learning-rate range test** — the recurrent notebooks sweep the LR from 1e-8 to 1e-3 across 100 epochs with a `LearningRateScheduler`, then read the optimal LR off the loss curve before the real training run. Huber loss, SGD with momentum 0.9.
- **LSTM vs GRU is a controlled swap** — windowing, scaling, LR schedule, and rollout are held identical, so the difference is attributable to the recurrent cell alone.
- **Transformer blocks** — LayerNorm → `MultiHeadAttention` (head size 256) → residual → LayerNorm → Conv1D feed-forward → residual, stacked, then global average pooling into a dense head.

## Data

`data/MSFT.csv` (9,643 rows, from 1986) and `data/NVDA.csv` (6,394 rows, from 1999), both daily OHLCV downloaded from Yahoo Finance. The notebooks currently train on MSFT; NVDA is included as a second series to test transfer.

## Running

```bash
pip install -r requirements.txt
jupyter notebook notebooks/
```

Notebooks read data via relative paths (`../data/MSFT.csv`) and are meant to be run from the `notebooks/` directory. They were originally developed in Google Colab, so the deep models expect a GPU runtime for reasonable training times.

## Caveats

This is a study of sequence-model behaviour on financial data, not a trading system. Prices are used directly rather than returns, the evaluation is a single holdout window rather than walk-forward cross-validation, and no transaction costs, slippage, or risk controls are modelled. Do not trade on it.
