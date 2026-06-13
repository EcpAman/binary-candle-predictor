# Project Structure

This project has two main parts: a Python FastAPI backend for candle analysis and machine learning, and a React frontend for the trading dashboard.

## Folder Tree

```text
trading-candle-predictor/
|-- backend/
|   |-- main.py                         # FastAPI routes for upload, train, predict, backtest, image detect
|   |-- candle_classifier.py            # OHLC cleanup and candle pattern classification rules
|   |-- feature_engineering.py          # EMA, RSI, ATR, Bollinger, trend, momentum, window features
|   |-- train_model.py                  # Logistic Regression, Random Forest, XGBoost training and saving
|   |-- backtest.py                     # Historical prediction simulation and accuracy/streak reports
|   |-- image_candle_detector.py        # OpenCV screenshot candle extraction
|   |-- requirements.txt                # Backend Python dependencies
|   |-- models/                         # Saved trained model files, ignored by git
|   |-- data/
|   |   |-- quotex-historical-data/      # Cloned data downloader repo
|   |   |   |-- download_data.py         # Run this to export Quotex OHLC CSVs
|   |   |   |-- verify_data.py           # Validate exported CSVs
|   |   |   |-- pyquotex/                # Patched Quotex client used by downloader
|   |
|-- frontend/
|   |-- package.json                    # Frontend scripts and dependencies
|   |-- index.html                      # Vite HTML entry
|   |-- tailwind.config.js              # Tailwind theme colors and scan paths
|   |-- postcss.config.js               # Tailwind/PostCSS setup
|   |-- src/
|   |   |-- main.jsx                    # React app mount
|   |   |-- App.jsx                     # Dashboard page, upload controls, API calls
|   |   |-- styles.css                  # Tailwind imports and global styles
|   |   |-- components/
|   |   |   |-- PredictionCard.jsx       # GREEN / RED / NO TRADE result card
|   |   |   |-- CandleTable.jsx          # Detected/classified candle table
|   |   |   |-- BacktestResults.jsx      # Backtest metrics and breakdowns
|   |   |   |-- MetricCard.jsx           # Small reusable metric tile
|
|-- run_backend.cmd                     # Starts backend on http://127.0.0.1:8000
|-- run_frontend.cmd                    # Starts frontend on http://127.0.0.1:5173 or next open port
|-- README.md                           # Setup, run, train, test, and safety instructions
|-- PROJECT_REQUIREMENTS.md             # Original product requirements
|-- PROJECT_STRUCTURE.md                # This visual guide
|-- .gitignore                          # Local env, cache, logs, models, build outputs
```

## Visual Map

```mermaid
flowchart TB
  %% Root
  Root["trading-candle-predictor"]

  %% Subgraph for Backend
  subgraph Backend ["backend/ (FastAPI & ML)"]
    direction TB
    API["main.py (API Endpoints)"]
    Classifier["candle_classifier.py (Candle Rules)"]
    Features["feature_engineering.py (Features)"]
    Training["train_model.py (Training)"]
    Backtest["backtest.py (Backtest Simulation)"]
    Image["image_candle_detector.py (OpenCV)"]
    Models["models/ (Saved Models)"]
    
    subgraph Data ["data/ (Historical Data)"]
      direction LR
      Download["download_data.py"]
      Verify["verify_data.py"]
    end
  end

  %% Subgraph for Frontend
  subgraph Frontend ["frontend/ (React Dashboard)"]
    direction TB
    Entry["src/main.jsx (Entry)"]
    App["src/App.jsx (Main App)"]
    Styles["src/styles.css (Tailwind)"]
    
    subgraph Components ["src/components/"]
      direction LR
      Prediction["PredictionCard.jsx"]
      Table["CandleTable.jsx"]
      Reports["BacktestResults.jsx"]
      Metric["MetricCard.jsx"]
    end
  end

  %% Scripts and Docs
  subgraph ScriptsDocs ["Scripts & Documentation"]
    direction LR
    RunBack["run_backend.cmd"]
    RunFront["run_frontend.cmd"]
    Readme["README.md"]
    Structure["PROJECT_STRUCTURE.md"]
  end

  Root --> Backend
  Root --> Frontend
  Root --> ScriptsDocs
```

## Data Flow

```mermaid
flowchart LR
  CSV["OHLC CSV upload"] --> BackendAPI["FastAPI backend"]
  Screenshot["Screenshot upload"] --> Detector["OpenCV detector"]
  Detector --> CandleRows["Approximate candle rows"]
  BackendAPI --> Classify["Classify candle type + context"]
  CandleRows --> Classify
  Classify --> Features["Build 20-candle features"]
  Features --> Train["Train models"]
  Train --> SavedModel["models/candle_model.joblib"]
  SavedModel --> Predict["Predict next candle"]
  Features --> Backtest["Backtest historical candles"]
  Predict --> UI["Frontend result:\nGREEN / RED / NO TRADE"]
  Backtest --> UI
```

## Mental Model

- `backend/` owns data cleaning, candle math, model training, prediction, and reports.
- `frontend/` owns the dashboard, file uploads, tables, and visual result cards.
- `backend/data/quotex-historical-data/` is only for collecting/exporting historical OHLC CSVs.
- `backend/models/` stores trained models after you click `Train`; these are local artifacts.
- The app should always communicate predictions as probabilistic research output, never guaranteed trading instructions.
