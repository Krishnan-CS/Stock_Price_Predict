from src.data_extraction import fetch_data, preprocess_data, extract_data, save_data_to_db
from src.model_building import build_models
from src.monitor import monitoring_and_retraining_loop

import pandas as pd

if __name__ == "__main__":
    # extract_data()
    # save_data_to_db()

    df_db = fetch_data()
    df = preprocess_data(df_db)
    da_metrics, reg_metrics = build_models(df)

    df_new = pd.read_csv("data_for_pred.csv")
    df_new_proc = preprocess_data(df_db)
    da_metrics_new, reg_metrics_new = build_models(df_new_proc)
    days_since_last_train = 10
    
    retrain = monitoring_and_retraining_loop(df_db, df_new, da_metrics, reg_metrics, da_metrics_new, reg_metrics_new, days_since_last_train)
    print(retrain)
