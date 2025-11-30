import mlflow
import joblib
import pandas as pd
from collections import Counter
import os

class LocalModelService:
    """
    Loads the best registered models for each horizon and performs prediction.
    """

    def __init__(self):
        # Load MLflow direction models
        self.direction_1d = mlflow.sklearn.load_model(f"models:/{'StockDirectionModel_1day'}/None")
        self.direction_1m = mlflow.sklearn.load_model(f"models:/{'StockDirectionModel_1month'}/None")
        self.direction_3m = mlflow.sklearn.load_model(f"models:/{'StockDirectionModel_3month'}/None")

        # Load price models (joblib)
        project_dir = os.path.dirname(os.path.abspath(__file__))
        models_dir = os.path.join(project_dir, "models")
        self.price_1d = joblib.load(os.path.join(models_dir, "model_1day.pkl"))[-1]
        self.price_1m = joblib.load(os.path.join(models_dir, "model_1month.pkl"))[-1]
        self.price_3m = joblib.load(os.path.join(models_dir, "model_3month.pkl"))[-1]


    
    def predict(self, df):
        """
        df is the dataframe after feature engineering.
        For raw data use predict_raw function.
        """
        if df.empty:
            raise ValueError("Input dataframe is empty.")

        preds = {}

        print("Model:", self.price_1d)
        print("Type:", type(self.price_1d))
        print("DF shape:", df.shape)
        print("DF columns:", df.columns)

        # ---------------- 1 DAY ----------------
        dir_1d = int(self.direction_1d.predict(df)[-1])
        latest_x = df.iloc[[-1]]
        price_1d = self.price_1d.predict(latest_x)[0]

        preds["1_day"] = {
            "direction": dir_1d,
            "adj_close": price_1d
        }

        # ---------------- 1 MONTH ----------------
        dir_1m = int(self.direction_1m.predict(df)[-1])
        price_1m = self.price_1m.predict(latest_x)[0]

        preds["1_month"] = {
            "direction": dir_1m,
            "adj_close": price_1m
        }

        # ---------------- 3 MONTH ----------------
        dir_3m = int(self.direction_3m.predict(df)[-1])
        price_3m = self.price_3m.predict(latest_x)[0]

        preds["3_month"] = {
            "direction": dir_3m,
            "adj_close": price_3m
        }

        return preds

    
    def predict_raw(self, df_raw):
        """
        df_raw must be a DataFrame of raw input rows.
        The pipeline transforms it into model-ready features.
        """
        if df_raw.empty:
            raise ValueError("Input dataframe is empty.")

        df_processed = self.pipeline.transform(df_raw)

        horizon_preds = {}

        for horizon, model in self.models.items():
            y_pred = model.predict(df_processed)
            horizon_preds[horizon] = int(y_pred[-1])  # last row prediction

        return {
            "1_day": horizon_preds.get("1d"),
            "1_month": horizon_preds.get("1m"),
            "3_month": horizon_preds.get("3m")
        }
