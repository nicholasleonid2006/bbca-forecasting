# Forecasting BBCA Stock Price with RNN, LSTM and GRU

Deep Learning GSLC project
Author: Nicholas Leonid, NIM 2802394595

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/<your-username>/bbca-lstm-forecasting/blob/main/notebooks/bbca_rnn_lstm_gru.ipynb)

## Contents
1. [Introduction](#1-introduction)
2. [Case Description](#2-case-description)
3. [Data Description](#3-data-description)
4. [Performance Analysis](#4-performance-analysis)
5. [Coding](#5-coding)
6. [How to Run](#6-how-to-run)

---

## 1. Introduction

Recurrent Neural Networks (RNNs) process sequences by passing a hidden state from one time step to the next, so each output can depend on the past. A plain RNN has trouble with long-term dependencies because of the vanishing gradient problem: during Backpropagation Through Time the gradient is multiplied by the recurrent weight matrix and the tanh derivative at every step, so it can shrink exponentially. The Long Short-Term Memory (LSTM) network addresses this with forget, input and output gates and an additive cell state. The Gated Recurrent Unit (GRU) is a lighter gated variant.

This project applies a SimpleRNN, an LSTM and a GRU to a real forecasting problem, the daily movement of an Indonesian bank stock, and compares them with a naive baseline.

## 2. Case Description

**Problem.** Predict the next trading day's price movement of Bank Central Asia (ticker `BBCA.JK`, Indonesia Stock Exchange) from the previous 30 trading days of market data.

**Why it is relevant.** Stock prices are a classic sequential problem: order matters and each value depends on its history. Price forecasting is a common benchmark for sequence models, and Indonesian banking stocks matter to local investors.

**Task.** Many-to-one time series regression. A window of 30 past days goes in, and the next-day log return comes out. The predicted price is then recovered from the return.

**Objectives**
1. Build SimpleRNN, LSTM and GRU forecasters.
2. Evaluate them on a held-out, chronologically later test period.
3. Test whether they beat the naive baseline "tomorrow equals today".

**Design choice: predict returns, not prices.** Prices are non-stationary. In this dataset the price falls from about 9,000 to about 5,000 IDR during the test period, so a model trained on price levels would face values outside its training range and tends to lag behind the real price. Daily log returns are roughly stationary, so the models predict the next-day return and the price is recovered as `Close[t] * exp(predicted return)`.

**Caveat.** Financial markets are noisy and close to a random walk, so beating the naive baseline is genuinely hard. The results are reported as they are. Nothing here is financial advice.

## 3. Data Description

| Item | Description |
|---|---|
| Source | Yahoo Finance, downloaded with the `yfinance` Python library |
| Ticker | `BBCA.JK` |
| Period | 2015-01-01 to 2026-11-01 (last trading day in the sample: 2026-10-30) |
| Frequency | Daily, trading days only |
| Columns | Open, High, Low, Close, Volume (prices in IDR, adjusted for splits and dividends) |
| Test period | roughly January 2025 to October 2026 (last 15% of the data) |

During the test period the price falls from about 9,000 to about 5,000 IDR, a strong downtrend that differs from most of the training history.

**Features.** Eight stationary features are computed from the raw data:

| Feature | Meaning |
|---|---|
| ret1, ret5, ret10 | Log return over 1, 5 and 10 days |
| vol10 | 10-day rolling standard deviation of daily returns |
| vol_chg | Change in log trading volume |
| rsi14 | Relative Strength Index (0 to 1) |
| ma_gap | Close relative to its 20-day moving average |
| hl_range | (High - Low) / Close |

**Target.** Next-day log return, `ln(Close[t+1] / Close[t])`.

**Preprocessing**
- Rows with missing values are dropped.
- Chronological split of 70% train, 15% validation and 15% test, with no shuffling across the split to avoid leaking future information.
- Features and target are standardized using statistics from the training set only.
- Sliding windows of 30 days, so each sample has shape `(30, 8)`.

The raw data is saved as `bbca_raw.csv` by the notebook (see `data/README.md`).

## 4. Performance Analysis

### Setup
- Models: SimpleRNN, LSTM, GRU. Each has 2 recurrent layers (64 and 32 units), dropout 0.3, a 16-unit dense layer and a 1-unit output.
- Adam optimizer (learning rate 1e-3), Huber loss, batch size 32, early stopping on validation loss (patience 20) and learning-rate reduction on plateau.
- Each architecture was trained with 3 random seeds and the predictions were averaged (ensemble).

### Metrics
| Metric | Meaning |
|---|---|
| RMSE, MAE (IDR), MAPE (%) | Error of the predicted next-day price |
| Bias (IDR) | Mean of actual minus predicted price. Near 0 is good. |
| Directional accuracy | How often the predicted up/down move matches the real one |
| Return R2 (OOS) | 1 - SSE(model) / SSE(zero prediction), in return space. Above 0 means the model beats the naive zero-return forecast. |
| Naive baseline | Predicts a return of 0, i.e. tomorrow's price equals today's |

### Results (test set)

| Model | RMSE (IDR) | MAE (IDR) | MAPE (%) | Bias (IDR) | Directional acc. (%) | Return R2 |
|---|---|---|---|---|---|---|
| SimpleRNN | 149.15 | 107.05 | 1.54 | -8.79 | 54.08 | 0.008 |
| LSTM | 153.11 | 111.13 | 1.59 | -15.92 | 47.55 | -0.037 |
| GRU | 149.44 | 108.03 | 1.55 | -11.57 | 52.91 | 0.008 |
| Naive (zero return) | 149.80 | 108.17 | 1.55 | -9.07 | n/a | 0.000 |
| Always up (reference) | n/a | n/a | n/a | n/a | 41.96 | n/a |

Correlation between predicted and actual next-day return: SimpleRNN 0.092, LSTM 0.108, GRU 0.099.

For the LSTM, the mean residual is -15.92 IDR with a standard deviation of about 152 IDR.

### Figures

![Training curves](images/training_curves.png)
![Test predictions](images/test_predictions.png)
![Residuals](images/residuals.png)
![Predicted vs actual return](images/return_scatter.png)
![Trading check](images/strategy_check.png)

### Analysis
1. **The models track the price but add almost nothing beyond the naive baseline.** SimpleRNN (149.15 IDR) and GRU (149.44 IDR) are essentially tied with the naive baseline (149.80 IDR), a difference of under 1 IDR on an error of about 150 IDR. The LSTM is slightly worse (153.11 IDR).
2. **The models explain almost none of the variance in returns.** Return R2 is 0.008 for SimpleRNN and GRU and -0.037 for the LSTM, and the correlations between predicted and actual returns are only 0.09 to 0.11. Training loss keeps falling while validation loss stays flat for all three architectures, which indicates that the networks fit noise in the training data rather than a repeatable pattern.
3. **Residuals are centered near zero.** The bias is small for all models (-8.8 to -15.9 IDR) and the residuals have no persistent drift, so the models do not systematically over- or under-predict during the downtrend.
4. **The LSTM's negative R2 despite the highest correlation is a calibration issue.** In the scatter plot its predicted returns reach about plus or minus 4%, while the GRU's stay near plus or minus 1%, so its large predictions add more error than they remove.
5. **Directional accuracy needs a fair reference.** "Always up" scores 41.96% because the test period was a bear market, so "always down" would score about 58%, higher than every model (SimpleRNN 54.08%, GRU 52.91%, LSTM 47.55%). The SimpleRNN's margin over 50% is small and not distinguishable from chance.
6. **The trading check is not evidence of skill.** Ending values of 1 unit were: buy and hold 0.561, LSTM strategy 0.748, GRU 0.998, SimpleRNN 1.167. Because the price fell by about 44%, any strategy that stays in cash on many days beats buy and hold. The ranking also disagrees with the other metrics (the LSTM has the highest correlation but not the best result), costs are ignored, and only one period is tested.
7. **The price plot looks good for a simple reason.** Tomorrow's price is close to today's, so a prediction near yesterday's price tracks the real line. In the zoomed plot the models react to the October drop one day after the real drop, the same as the naive baseline.

### Conclusion
SimpleRNN, LSTM and GRU all learn the general shape of the BBCA series, but none gives useful predictive information beyond "tomorrow equals today". Next-day returns of this stock are nearly unpredictable from past prices and volume, which is consistent with weak-form market efficiency. Predicting returns instead of price levels avoids the lag and bias that come with trending, non-stationary prices, and the evaluation against a naive baseline shows how much (or how little) the neural networks add.

### Limitations
- One stock, one test period, and a single chronological split (no walk-forward validation).
- The test period is a strong downtrend, which affects directional accuracy and the trading check.
- Only price and volume features. No news, macroeconomic variables, index data (IHSG) or exchange rates.
- The trading check ignores transaction costs and taxes.

### Possible improvements
Add external features (IHSG index, USD/IDR, interest rates, news sentiment), use walk-forward validation over several periods, treat direction as a classification task, and test other architectures such as bidirectional or attention-based models.

## 5. Coding

```
bbca-lstm-forecasting/
├── README.md
├── requirements.txt
├── notebooks/
│   └── bbca_rnn_lstm_gru.ipynb     full pipeline
├── data/
│   └── README.md                   data source and how to save bbca_raw.csv
└── images/                         figures used in this README
```

Main steps of the notebook:
1. Install and import libraries, set configuration.
2. Download the data with `yfinance`.
3. Engineer eight stationary features and the next-day return target.
4. Build 30-day windows with a chronological split and train-only scaling.
5. Define SimpleRNN, LSTM and GRU models and train 3 seeds of each with early stopping.
6. Evaluate against the naive baseline (RMSE, MAE, MAPE, bias, directional accuracy, return R2).
7. Plot predictions, residuals, predicted-vs-actual returns, and a simple trading check.
8. Save the models and make a demonstration next-day forecast.

Core model definition:

```python
def build_model(cell, name, seed):
    tf.keras.utils.set_random_seed(seed)
    mdl = models.Sequential([
        layers.Input(shape=(WINDOW, len(FEATURES))),
        cell(64, return_sequences=True),
        layers.Dropout(0.3),
        cell(32),
        layers.Dropout(0.3),
        layers.Dense(16, activation="relu"),
        layers.Dense(1),
    ], name=f"{name}_{seed}")
    mdl.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss=tf.keras.losses.Huber())
    return mdl
```

Demonstration forecast (not advice): the last close was 4,980 IDR on 2026-10-30, and the LSTM predicted a next-day return of -1.10%, or about 4,925 IDR. The LSTM was the weakest model in the evaluation, so this only shows how the model is used.

## 6. How to Run

**Google Colab**
1. Open `notebooks/bbca_rnn_lstm_gru.ipynb` in Colab using the badge above.
2. Choose Runtime > Run all. Training 9 models takes a few minutes.
3. Results are saved in `outputs/` (data, plots, `results.csv`, models).

**Locally**
```bash
pip install -r requirements.txt
jupyter notebook notebooks/bbca_rnn_lstm_gru.ipynb
```

Yahoo Finance data can change slightly between downloads (adjusted prices), so exact numbers may differ a little when re-run.

## Disclaimer
This project is for learning purposes only. The predictions are not investment advice.
