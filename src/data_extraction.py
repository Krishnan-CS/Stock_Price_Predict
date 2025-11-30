# ----------------------------------------
# Import libraries
# ----------------------------------------

from src.feature_engineering import feature_engineering_batch_data

import os
from dotenv import load_dotenv
load_dotenv()

import pandas as pd
import numpy as np
from datetime import datetime

import yfinance as yf
from fredapi import Fred

import supabase
from supabase import create_client

import json
import asyncio

import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import feedparser

import vaderSentiment
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
import aiohttp


# ----------------------------------------
# Setup API keys, Clients, Global Variables
# ----------------------------------------

# Get the API keys from env file
SUPABASE_URL = os.getenv("SUPABASE_URL")
SUPABASE_KEY = os.getenv("SUPABASE_KEY")

FRED_API_KEY = os.getenv("FRED_API_KEY")
fred = Fred(api_key=FRED_API_KEY)

BATCH_TABLE = "daily_data"
STREAM_TABLE = "stream_data"
STREAM_FREQ = 300  # seconds

TICKER = "GOOG"
SECTOR_TICKER = "XLK"
START_DATE = (datetime.utcnow() - pd.DateOffset(years=5)).strftime("%Y-%m-%d")

# ----------------------------------------
# Functions
# ----------------------------------------
def fetch_data_supabase(table_name, chunk_size=1000):
    '''
    Fetch data from supabase based on chunk_size.
    Combine the chunks and return all rows.
    Chunking prevents time out errors and improves scalability.
    '''
    offset = 0
    all_rows = []
    # create clients
    supabase = create_client(SUPABASE_URL, SUPABASE_KEY)

    while True:
        resp = (
            supabase.table(table_name)
            .select("*")
            .range(offset, offset + chunk_size - 1)
            .execute()
        )

        rows = resp.data or []

        if not rows:
            break

        all_rows.extend(rows)
        offset += chunk_size

    return all_rows

def fetch_data():
    all_data = fetch_data_supabase(BATCH_TABLE)
    df_fromdb = pd.DataFrame(all_data)
    return df_fromdb

# ----------------------------------------
# Data preprocessing
# ----------------------------------------
def clean_data(df_fromdb):
    '''
    Clean and index the data
    '''
    # Remove row which contains TEST and create a copy before pre-processing
    df = df_fromdb[df_fromdb['ticker'].str.upper() != 'TEST'].copy()

    # Drop id, inserted_at, ticker columns
    df = df.drop(columns=['id', 'inserted_at', 'ticker'], axis=1)

    # Set date as index
    df.set_index("date", inplace=True)
    df.index = pd.to_datetime(df.index, errors="coerce")  # Convert to date time format
    df = df.sort_index()  # Sort by index to ensure that the data is properly arranged.
    return df


def preprocess_data(df_in):
    df = clean_data(df_in)
    df_out = feature_engineering_batch_data(df)
    return df_out


# ----------------------------------------
# Data extraction
# ----------------------------------------
# OHCLV data
def fetch_yahoo_data(ticker: str, start: str):
    """
    Fetch OHLCV data for specified ticker based on start date
    """
    df = yf.download(
        ticker,
        start=start,
        progress=False,
        auto_adjust=True
    )

    df.index = pd.to_datetime(df.index)

    # Normalize column names: If MultiIndex, extract the FIRST level; otherwise, convert to lowercase
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [col[0].lower() for col in df.columns.values]
    else:
        df.columns = [c.lower() for c in df.columns]

    keep = ["open", "high", "low", "close", "volume"]
    df = df[[c for c in keep if c in df.columns]].copy()

    # Rename columns to include ticker for clarity when merged
    df.columns = [f"{col}_{ticker.lower()}" for col in df.columns]

    return df

# ----------------------------------------
# XLK data
def fetch_sector_metrics(ticker: str, start: str):
    """
    Get XLK data for specified ticker based on start date
    """
    df = yf.download(
        ticker,
        start=start,
        progress=False,
        auto_adjust=True   # same simple behavior
    )

    df.index = pd.to_datetime(df.index)

    # Normalize column names: If MultiIndex, extract the FIRST level; otherwise, convert to lowercase
    if isinstance(df.columns, pd.MultiIndex):
        # Extract the first level (e.g., 'Open', 'High') from the MultiIndex tuples
        df.columns = [col[0].lower() for col in df.columns.values]
    else:
        df.columns = [c.lower() for c in df.columns]

    # keep simple clean columns
    df = df[["close", "volume"]].copy()

    # XLK metrics
    df["xlk_close"] = df["close"]
    df["xlk_return"] = df["close"].pct_change()
    df["xlk_volume"] = df["volume"]

    # Drop original 'close' and 'volume' columns to keep only the prefixed ones
    df = df.drop(columns=['close', 'volume'])

    return df[["xlk_close", "xlk_return", "xlk_volume"]]

# ----------------------------------------
# Macroeconomic data
macro_series = {
    "sp500": "SP500",
    "dgs10": "DGS10",
    "vixcls": "VIXCLS",
    "fedfunds": "FEDFUNDS",
    "unrate": "UNRATE",
    "gdpc1": "GDPC1"
}

def fetch_fred_data(series_dict, start_date):
    """
    Fetch FRED data for macro series
    5 years, daily, forward-fill + backfill, NO NaNs.
    """
    start = pd.to_datetime(start_date)
    end = pd.to_datetime("today")

    # Create daily index for 5 years
    macro = pd.DataFrame(index=pd.date_range(start, end, freq="D"))
    
    for col, code in series_dict.items():
        try:
            s = fred.get_series(code, observation_start=start)
            s.index = pd.to_datetime(s.index)
            macro[col] = s
        except Exception as e:
            print(f"FRED ERROR {code}: {e}")
            continue

    # Forward fill monthly/quarterly → daily
    macro = macro.ffill()

    # Backfill FIRST row → NO NaNs anywhere
    macro = macro.bfill()

    return macro

def extract_data():
    goog_df = fetch_yahoo_data(TICKER, START_DATE)
    xlk_df = fetch_sector_metrics(SECTOR_TICKER, START_DATE)
    macro_df = fetch_fred_data(macro_series, START_DATE)

    # Merge dataframes and save data
    merged_df = (
        goog_df
        .join(xlk_df, how="left")
        .join(macro_df, how="left")
    )

    merged_df = merged_df.ffill().bfill()
    merged_df["inserted_at"] = pd.Timestamp.utcnow()
    merged_df.to_csv("batch_5yr_data.csv")



# ----------------------------------------
# Stream Layer
# ----------------------------------------

# Fetch live price
def fetch_live_price(ticker):
    df = yf.download(
        ticker,
        period="1d",
        interval="1m",
        progress=False,
        auto_adjust=True
    )

    last = df.tail(1).iloc[0]

    return {
        "open": float(last["Open"]),
        "high": float(last["High"]),
        "low": float(last["Low"]),
        "close": float(last["Close"]),
        "volume": int(last["Volume"]),
    }

tokenizer = AutoTokenizer.from_pretrained("ProsusAI/finbert")
model = AutoModelForSequenceClassification.from_pretrained("ProsusAI/finbert")

# ----------------------------------------
# Sentiment data
# ----------------------------------------

# Calculate sentiment score with Finbert 
def finbert_score(text):
    tokens = tokenizer(text, return_tensors="pt", truncation=True)
    out = model(**tokens)
    probs = torch.softmax(out.logits, dim=1).detach().numpy()[0]

    labels = ["negative", "neutral", "positive"]
    idx = probs.argmax()

    return labels[idx], float(probs[idx])

# ----------------------------------------
# Fetch news
def fetch_today_news():
    url = "https://news.google.com/rss/search?q=Google+stock&hl=en-US&gl=US&ceid=US:en"
    feed = feedparser.parse(url)

    headlines = []
    scores = []

    for item in feed.entries[:20]:
        title = item.title
        direction, score = finbert_score(title)

        headlines.append(title)
        scores.append(score)

    if len(scores) == 0:
        return 0.0, 0.0, 0, [], [], "neutral", 0.0

    sentiment_mean = float(pd.Series(scores).mean())
    sentiment_std = float(pd.Series(scores).std())
    sentiment_count = len(scores)

    # pick primary sentiment from strongest headline
    idx = scores.index(max(scores))
    primary_dir, primary_score = finbert_score(headlines[idx])

    return (
        sentiment_mean,
        sentiment_std,
        sentiment_count,
        headlines,
        scores,
        primary_dir,
        primary_score
    )


# ----------------------------------------
# Load cache
def load_cache():
    row = supabase.table("cache_state").select("*").eq("id", 1).execute().data[0]
    last_macro = row["last_macro"]
    last_sentiment = row["last_sentiment"]
    return last_macro, last_sentiment

# ----------------------------------------
# FETCH MACROS
def fetch_macros():
    series_map = {
        "sp500": "SP500",
        "dgs10": "DGS10",
        "vixcls": "VIXCLS",
        "fedfunds": "FEDFUNDS",
        "unrate": "UNRATE",
        "gdpc1": "GDPC1"
    }

    macros = {}

    for col_name, fred_code in series_map.items():
        try:
            data = fred.get_series(fred_code)
            if data is not None and not data.dropna().empty:
                macros[col_name] = float(data.dropna().iloc[-1])
            else:
                macros[col_name] = None
        except Exception:
            macros[col_name] = None

    return macros

async def stream_loop():
    print("STREAM LOOP STARTED")

    while True:
        try:
            now = pd.Timestamp.utcnow()

            # --- Price Data ---
            goog = fetch_live_price("GOOG")
            xlk  = fetch_live_price("XLK")

            # --- Macros ---
            last_macro, _ = load_cache()

            # --- Sentiment ---
            (
                mean_senti,
                std_senti,
                count_senti,
                headline_list,
                sentiment_list,
                senti_dir,
                senti_score
            ) = fetch_today_news()

            # --- Build Payload Matching EXACT DB Columns ---
            payload = {
                "timestamp": now.isoformat(),
                "ticker": "GOOG",

                # GOOG core
                "open": goog["open"],
                "high": goog["high"],
                "low": goog["low"],
                "close": goog["close"],
                "volume": goog["volume"],

                # GOOG prefixed
                "open_goog": goog["open"],
                "high_goog": goog["high"],
                "low_goog": goog["low"],
                "close_goog": goog["close"],
                "volume_goog": goog["volume"],

                # XLK
                "open_xlk": xlk["open"],
                "high_xlk": xlk["high"],
                "low_xlk": xlk["low"],
                "close_xlk": xlk["close"],
                "volume_xlk": xlk["volume"],

                # Macros
                "sp500": last_macro.get("sp500"),
                "dgs10": last_macro.get("dgs10"),
                "vixcls": last_macro.get("vixcls"),
                "fedfunds": last_macro.get("fedfunds"),
                "unrate": last_macro.get("unrate"),
                "gdpc1": last_macro.get("gdpc1"),

                # Sentiment lists
                "headline_list": headline_list,
                "sentiment_list": sentiment_list,

                # Sentiment summary
                "sentiment_mean": mean_senti,
                "sentiment_std": std_senti,
                "sentiment_count": count_senti,

                # Primary sentiment
                "sentiment_dir": senti_dir,
                "sentiment_score": senti_score
            }

            # --- Insert to Supabase ---
            result = supabase.table("stream_data").insert(payload).execute()
            await asyncio.sleep(300)

        except Exception as e:
            print("STREAM ERROR:", e)
            await asyncio.sleep(10)

async def start_stream():
    asyncio.create_task(stream_loop())
    print("STREAM RUNNING IN BACKGROUND")

async def start_stream_main():
    await start_stream()

# ----------------------------------------
# Save Batch Table to Database 
# ----------------------------------------
async def save_batch_table_to_db():
    # 1. Rename columns to match Supabase schema
    batch_df = batch_df.rename(columns={
        "timestamp": "date",
        "open_goog": "open",
        "high_goog": "high",
        "low_goog": "low",
        "close_goog": "close",
        "volume_goog": "volume"
    })

    # Add adjclose (same as close unless you have real adjusted)
    batch_df["adjclose"] = batch_df["close"]

    # Select ONLY columns that exist in the table
    batch_df = batch_df[
        [
            "date",
            "ticker",
            "open", "high", "low", "close", "adjclose", "volume",
            "xlk_close", "xlk_return", "xlk_volume",
            "sp500", "dgs10", "vixcls", "fedfunds", "unrate", "gdpc1"
        ]
    ]

    # Format date as YYYY-MM-DD
    batch_df["date"] = pd.to_datetime(batch_df["date"]).dt.strftime("%Y-%m-%d")

    # Convert to records
    records = batch_df.to_dict(orient="records")

    # Insert in chunks of 500
    for start in range(0, len(records), 500):
        chunk = records[start : start + 500]
        print("\nInserting chunk:", start)
        res = supabase.table("daily_data").insert(chunk).execute()
        print("RESULT:", res)


async def save_data_to_db():
    await start_stream_main()  # Save stream data to db
    await save_batch_table_to_db()  # Save batch data to db
