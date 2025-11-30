# Stock Forecasting Pipeline

This repository contains a minimal, modular system for loading trained forecasting models, generating closing-price predictions for multiple horizons (1d, 1m, 3m), and triggering retraining based on drift/performance checks.

## 🚀 Features
- Walk-forward trained models
- Predict closing prices of stock
- Drift detection logic for DA/RMSE degradation
- Unified monitoring function returning a retraining flag
- Ready for expansion into Prefect/Airflow later, but works standalone

---

## 📁 Repository Structure
```
project/
│
├── models/
│   ├── model_1day.pkl
│   ├── model_1month.pkl
│   └── model_3month.pkl
│
├── src/
│   ├── data_extraction.py
│   ├── deploy.py
│   └── feature_engineering.py
|   └── model_building.py
|   └── monitor.py
│
├── main.py
└── app.py
├── README.md
└── requirements.txt
```


### 1. Clone the repo
```bash
git clone https://github.com/<your-username>/<repo-name>.git
cd <repo-name>
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

## 3. Prediction Workflow
1. Run "python main.py" to build the models.
2. Load the data (Data should be in a format similar to data_for_pred.csv)
3. streamlit run app.py
4. Use "Run prediction" button in the UI

## Future Extensions
- Improved retraining loop using Airflow / Prefect.
- Improved stock price prediction models.
