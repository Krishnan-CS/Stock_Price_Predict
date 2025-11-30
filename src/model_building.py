import mlflow
import mlflow.xgboost
import mlflow.sklearn
import joblib
import os

import xgboost as xgb
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split, TimeSeriesSplit
from sklearn.metrics import accuracy_score, log_loss, mean_squared_error, mean_absolute_error, mean_absolute_percentage_error

from datetime import datetime
from itertools import product

def xgb_classifier_with_tuning(X_train, X_test, y_train, y_test, param_grid, horizon_name):

    best_model = None
    best_score = -1
    best_params = None

    # Generate all combinations
    keys = list(param_grid.keys())
    values = list(param_grid.values())

    # For Model registry
    mlflow.set_experiment(horizon_name)

    for combo in product(*values):
        params = dict(zip(keys, combo))

        with mlflow.start_run():
            mlflow.log_params(params)

            model = xgb.XGBClassifier(
                n_estimators=300,
                objective="binary:logistic",
                eval_metric="logloss",
                tree_method="hist",
                **params
            )

            model.fit(X_train, y_train)

            # Evaluate
            preds = model.predict(X_test)
            da = (preds == y_test).mean()

            mlflow.log_metric("directional_accuracy", float(da))

            # Track best
            if da > best_score:
                best_score = da
                best_model = model
                best_params = params

            mlflow.sklearn.log_model(model, "model", registered_model_name=f"StockDirectionModel_{horizon_name}")

    return best_model, best_params, best_score


def train_test_split_data(df, target):
    '''
    Create the train test split
    '''
    X = df.drop(columns=["close_next", "adj_close_next", "adj_close_next_21", "adj_close_next_63", "direction_next", "direction_next_21", "direction_next_63"])
    y = df[target]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, shuffle=False
    )

    return X_train, X_test, y_train, y_test


def walk_forward_train(df, target, horizon, min_train=1000):
    """
    Trains a walk forward model. Expanding window approach.
    min_train: Minimum number of observations used for the first model.

    Returns:
        models: list of trained XGBRegressor models
        test_indices: list of indices where predictions should be made
    """
    models = []
    test_indices = []
    step_size = 21   # ~1 month

    for t in range(min_train, len(df) - horizon, step_size):
        train_df = df.iloc[:t]
        test_idx = t + horizon

        # Drop target variables which are used by this and other models
        drop_cols = ["close_next", "adj_close_next", "adj_close_next_21", "adj_close_next_63", "direction_next", "direction_next_21", "direction_next_63"]
        X_train = train_df.drop(columns=drop_cols, axis=1)
        y_train = train_df[target]

        model = xgb.XGBRegressor(
            n_estimators=300,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            objective="reg:squarederror",
            tree_method="hist"
        )
        model.fit(X_train, y_train)

        models.append(model)
        test_indices.append(test_idx)

    return models, test_indices

def rolling_window_train(df, target, window_size=500, horizon=21):
    """
    Trains a walk forward model. Rolling-window walk-forward evaluation.
    min_train: Minimum number of observations used for the first model.

    Returns:
        models: list of trained XGBRegressor models
        test_indices: list of indices where predictions should be made
    """
    models = []
    test_indices = []
    step_size = 21   # ~1 month

    for end in range(window_size, len(df) - horizon, step_size):
        start = end - window_size
        train_df = df.iloc[start:end]
        test_idx = end

        # Drop target variables which are used by this and other models
        drop_cols = ["close_next", "adj_close_next", "adj_close_next_21", "adj_close_next_63", "direction_next", "direction_next_21", "direction_next_63"]
        X_train = train_df.drop(columns=drop_cols, axis=1)
        y_train = train_df[target]

        model = xgb.XGBRegressor(
            n_estimators=300,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            objective="reg:squarederror",
            tree_method="hist"
        )
        model.fit(X_train, y_train)

        models.append(model)
        test_indices.append(test_idx)

    return models, test_indices


def walk_forward_predict(df, models, test_indices, target):
    """
    Given saved models + test indices, generates predictions.
    """
    preds = []
    true_vals = []
    dates = []

    # Drop target variables which are used by this and other models
    drop_cols = ["close_next", "adj_close_next", "adj_close_next_21", "adj_close_next_63", "direction_next", "direction_next_21", "direction_next_63"]
    X_all = df.drop(columns=drop_cols)

    for model, idx in zip(models, test_indices):
        X_test = X_all.iloc[idx:idx+1]
        pred = model.predict(X_test)[0]

        preds.append(pred)
        true_vals.append(df[target].iloc[idx])
        dates.append(df.index[idx])

    return pd.DataFrame({
        "date": dates,
        "predicted_value": preds,
        "true_value": true_vals
    })

def rolling_window_predict(df, models, test_indices, target, window_size = 500):
    """
    Given saved models + test indices, generates predictions.
    """
    preds = []
    true_vals = []
    dates = []

    # Drop target variables which are used by this and other models
    drop_cols = ["close_next", "adj_close_next", "adj_close_next_21", "adj_close_next_63", "direction_next", "direction_next_21", "direction_next_63"]
    X_all = df.drop(columns=drop_cols)

    for model, idx in zip(models, test_indices):
        X_test = X_all.iloc[idx - window_size:idx]
        pred = model.predict(X_test)[0]

        preds.append(pred)
        true_vals.append(df[target].iloc[idx])
        dates.append(df.index[idx])

    return pd.DataFrame({
        "date": dates,
        "predicted_value": preds,
        "true_value": true_vals
    })


def build_walk_forward_models(df):
    '''
    Walk forward model will use XGB Regressor to predict the stock prices
    '''
    # Model for predicting the daily stock price
    models_daily, idx_daily = walk_forward_train(df, target="adj_close_next", horizon=1, min_train=1000)

    # Model for predicting the stock price at 1 month horizon
    models_1month, idx_1month = rolling_window_train(df, target="adj_close_next_21", horizon=21)

    # Model for predicting the stock price at 3 month horizon
    models_3month, idx_3month = rolling_window_train(df, target="adj_close_next_63", horizon=63)

    # Save the models
    project_dir = os.path.dirname(os.path.abspath(__file__))
    models_dir = os.path.join(project_dir, "models")
    os.makedirs(models_dir, exist_ok=True)   # create if missing
    joblib.dump(models_daily, os.path.join(models_dir, "model_1day.pkl"))
    joblib.dump(models_1month, os.path.join(models_dir, "model_1month.pkl"))
    joblib.dump(models_3month, os.path.join(models_dir, "model_3month.pkl"))


    res_daily = walk_forward_predict(df, models_daily, idx_daily, target="adj_close_next")
    res_1month = rolling_window_predict(df, models_1month, idx_1month, target="adj_close_next_21")
    res_3month = rolling_window_predict(df, models_3month, idx_3month, target="adj_close_next_63")

    rmse_daily = np.sqrt(mean_squared_error(res_daily["true_value"], res_daily["predicted_value"]))
    mae_daily  = mean_absolute_error(res_daily["true_value"], res_daily["predicted_value"])
    mape_daily = mean_absolute_percentage_error(res_daily["true_value"], res_daily["predicted_value"])

    rmse_1month = np.sqrt(mean_squared_error(res_1month["true_value"], res_1month["predicted_value"]))
    mae_1month  = mean_absolute_error(res_1month["true_value"], res_1month["predicted_value"])
    mape_1month = mean_absolute_percentage_error(res_1month["true_value"], res_1month["predicted_value"])

    rmse_3month = np.sqrt(mean_squared_error(res_3month["true_value"], res_3month["predicted_value"]))
    mae_3month  = mean_absolute_error(res_3month["true_value"], res_3month["predicted_value"])
    mape_3month = mean_absolute_percentage_error(res_3month["true_value"], res_3month["predicted_value"])

    metrics = {}
    metric_values = [[np.round(rmse_daily, 4), np.round(mae_daily, 4), np.round(mape_daily, 4)], 
                     [np.round(rmse_1month, 4), np.round(mae_1month, 4), np.round(mape_1month, 4)], 
                     [np.round(rmse_3month, 4), np.round(mae_3month, 4), np.round(mape_3month, 4)]]
    
    horizons = ["1day", "1month", "3month"]
    for horizon, metric_value in zip(horizons, metric_values):
        metrics[horizon] = metric_value

    return metrics


def build_models(df):
    '''
    This method builds all the different models for stock price prediction
    '''

    params = {
        "max_depth": [3, 4],
        "learning_rate": [0.05, 0.1],
        "subsample": [0.8, 1.0]
    }

    da_metrics = {}

    target_vars = ["direction_next", "direction_next_21", "direction_next_63"]
    horizons = ["1day", "1month", "3month"]
    for target, horizon in zip(target_vars, horizons):
        X_train, X_test, y_train, y_test = train_test_split_data(df, target)
        best_model, best_params, best_score = xgb_classifier_with_tuning(X_train, X_test, y_train, y_test, params, horizon)
        
        da_metrics[horizon] = np.round(best_score, 4)

    reg_metrics = build_walk_forward_models(df)

    return da_metrics, reg_metrics