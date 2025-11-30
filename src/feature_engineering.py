# ----------------------------------------
# Import libraries
# ----------------------------------------
import pandas as pd
import numpy as np

def create_target_variables_batch(df_in):
    df = df_in.copy()
    df["close_next"] = df["close"].shift(-1)

    # Targets to predict returns
    df["adj_close_next"] = df["adjclose"].shift(-1)  # Next day prediction
    df["adj_close_next_21"] = df["adjclose"].shift(-21)  # 1 month horizon
    df["adj_close_next_63"] = df["adjclose"].shift(-63)  # 3 month horizon

    # Targets to predict direction: 1 = up, 0 = down
    df["direction_next"] = (df["adj_close_next"] > df["adjclose"]).astype(int)  # Next day  
    df["direction_next_21"] = (df["adj_close_next_21"] > df["adjclose"]).astype(int)  # 1 month
    df["direction_next_63"] = (df["adj_close_next_63"] > df["adjclose"]).astype(int)  # 3 months

    return df

# Relative Strength Index
def rsi(series, window=14):
    delta = series.diff()
    up = delta.clip(lower=0)
    down = -1*delta.clip(upper=0)
    ma_up = up.rolling(window).mean()
    ma_down = down.rolling(window).mean()
    rs = ma_up / (ma_down + 1e-9)
    return 100 - (100 / (1 + rs))

def create_feature_engineering_columns(df_in):
    df = df_in.copy()
    # Basic returns
    df.loc[:, "ret_1"] = np.log(df["close"] / df["close"].shift(1))
    df.loc[:, "hl_range"] = (df["high"] - df["low"]) / df["close"]
    df.loc[:, "oc_range"] = (df["close"] - df["open"]) / df["open"]
    df.loc[:, "vol_change"] = df["volume"] / df["volume"].shift(1) - 1

    # Rolling stats: Simple moving average, standard deviation and momentum
    # Create ma for 3, 10, 21 trading days
    for w in [3, 10, 21]:
        df[f"ma_{w}"] = df["close"].rolling(w).mean()

    # Create std for 10 and 21 days. 3 day window would be too noisy
    for w in [10, 21]:
        df[f"std_{w}"] = df["close"].rolling(w).std()

    # Create momentum for short term impact
    for w in [3, 10]:
        df[f"mom_{w}"] = df["close"] / df["close"].shift(w) - 1

    # Adding Relative strength index and Moving Average Convergence Divergence (12,26)
    df["rsi_14"] = rsi(df["close"], 14)
    ema12 = df["close"].ewm(span=12, adjust=False).mean()  # Exponential Moving Average
    ema26 = df["close"].ewm(span=26, adjust=False).mean()
    df["macd"] = ema12 - ema26
    df["macd_signal"] = df["macd"].ewm(span=9, adjust=False).mean()
    df["macd_hist"] = df["macd"] - df["macd_signal"]

    # Create Calendar features like day of week, day and month
    df["dow"] = df.index.dayofweek
    df["day"] = df.index.day
    df["month"] = df.index.month

    # Create lags and diffs for macros
    # For each macro column, create:
    # - 1-day and 7-day percent changes
    # - lagged versions at 21, and 63 trading days (1 month, 3 months)
    macro_cols = ['sp500', 'vixcls', 'dgs10', 'fedfunds', 'unrate', 'gdpc1', 'xlk_close', 'xlk_volume', 'xlk_return']

    for col in macro_cols:
        if col != "xlk_return":  # xlk_return is already a return. Percentage change should not be done for this variable.
            df[f"{col}_pct_1"] = df[col].pct_change(1)   # 1-day % change
            df[f"{col}_pct_7"] = df[col].pct_change(7)   # 1-week % change
        for lag in [21,63]:
            df[f"{col}_lag{lag}"] = df[col].shift(lag)  # lagged levels

    # Drop raw macro columns since their effect has been captured through lags and percentage changes
    df = df.drop(columns=macro_cols)

    # Now drop raw OHLCV columns since we have created the derived features from them
    df = df.drop(columns=["open", "high", "low", "close", "volume"])

    # Drop rows with NA (introduced from rolling features)
    df = df.dropna()

    return df


def feature_engineering_batch_data(df_in):
    df = df_in.copy()
    df1 = create_target_variables_batch(df)
    df_out = create_feature_engineering_columns(df1)

    return df_out

