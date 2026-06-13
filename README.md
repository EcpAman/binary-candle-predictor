# Trading Candle Predictor

Production-oriented research app for 1-minute OHLC candle analysis, candle classification, next-candle color prediction, screenshot detection, and backtesting.

Important: this is not financial advice. Predictions are probabilistic and not guaranteed. Use only for study and paper trading. The app never says to take a trade; it returns `GREEN`, `RED`, or `NO TRADE`.

## What It Builds

- FastAPI backend with CSV upload, model training, prediction, screenshot detection, and backtesting.
- React + Vite + Tailwind dashboard with dark trading UI.
- Mathematical candle rules for Doji, Hammer, Inverted Hammer, Shooting Star, Pin Bar, Marubozu, Spinning Top, Engulfing, Inside Bar, and Outside Bar.
- Feature windows from the latest 20 candles by default.
- Logistic Regression and Random Forest model comparison, plus XGBoost when available.
- Walk-forward validation and newer-candle holdout testing.
- Risk filters that produce `NO TRADE` when confidence or market structure is weak.

## Data Source

The requested data repo is cloned into:

```text
backend/data/quotex-historical-data
```

That repository provides a Quotex historical data downloader. To export OHLC data, follow its `.env` setup, then run:

```bash
cd backend/data/quotex-historical-data
python download_data.py
```

Upload the exported CSV in this app. Use a demo account for data collection.

## Backend Setup

```bash
cd trading-candle-predictor/backend
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
uvicorn main:app --reload --host 127.0.0.1 --port 8000
```

On Windows after dependencies are installed, you can also run:

```bat
run_backend.cmd
```

API docs:

```text
http://127.0.0.1:8000/docs
```

## Frontend Setup

```bash
cd trading-candle-predictor/frontend
npm install
npm run dev
```

On Windows:

```bat
run_frontend.cmd
```

Open:

```text
http://localhost:5173
```

## Sample CSV Format

```csv
timestamp,open,high,low,close,volume
2026-06-13 09:00:00,1.08210,1.08280,1.08190,1.08255,42
2026-06-13 09:01:00,1.08255,1.08270,1.08200,1.08218,37
2026-06-13 09:02:00,1.08218,1.08295,1.08210,1.08290,51
```

Accepted aliases include `time` or `datetime` for `timestamp`, and `ticks` for `volume`.

## How To Train

1. Export or prepare a CSV with `timestamp, open, high, low, close`.
2. Start the backend and frontend.
3. Upload the CSV.
4. Click `Train`.
5. Review model comparison, walk-forward score, holdout accuracy, precision, recall, F1-score, and confusion matrix.

The saved model is written to:

```text
backend/models/candle_model.joblib
```

## How To Test

- Click `Analyze` to classify candles and inspect the derived table.
- Click `Predict` to get `GREEN`, `RED`, or `NO TRADE` from the latest candle window.
- Click `Backtest` to evaluate historical performance against actual next candles.
- Adjust the confidence threshold between 55% and 80%.

Backtesting reports:

- Raw model accuracy
- Filtered accuracy
- Wins/losses in paper simulation
- Longest winning and losing streak
- Performance by trend condition
- Performance by candle pattern
- Performance by volatility bucket
- Whether raw accuracy is better than random 50%

## Screenshot Mode

Upload a chart screenshot and click `Detect Image`. The backend uses OpenCV color masks to estimate candle bodies and wicks, then converts relative pixel geometry into candle-like OHLC values.

Screenshot mode is less reliable than OHLC CSV data because chart scaling, colors, overlays, compression, and cropped candles can distort candle geometry.

## Safety Rules

The app uses these filters before showing a directional prediction:

- `NO TRADE` below the selected confidence threshold.
- `NO TRADE` in sideways markets.
- `NO TRADE` in unclear support/resistance zones.
- `NO TRADE` when candle range is too small.
- `NO TRADE` after very large volatility spikes.
- Paper trading mode by default.
- Stop after 2 losses in the backtest simulation.
- Maximum 3 trades per manual session is recommended.

Again: this app is for education and research. It does not promise profit and must not be used to auto-place trades.
