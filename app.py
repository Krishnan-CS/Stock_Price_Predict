# Use this file for StreamLit interface
import streamlit as st
import pandas as pd
from src.deploy import LocalModelService
from src.data_extraction import preprocess_data

st.set_page_config(page_title="Stock Direction Predictor", layout="centered")

st.title("Stock Direction Predictor")
st.caption("1-Day, 1-Month, 3-Month Outlook")

service = LocalModelService()


if st.button("Run Prediction"):
    data_for_prediction = pd.read_csv("data_for_pred.csv")
    data_df = preprocess_data(data_for_prediction)
    X = data_df.drop(columns=["close_next", "adj_close_next", "adj_close_next_21", "adj_close_next_63", "direction_next", "direction_next_21", "direction_next_63"])

    preds = service.predict(X)
    st.write("Today's price:", 51.93708038)
    st.subheader("Model Outputs")
    st.write(preds)
