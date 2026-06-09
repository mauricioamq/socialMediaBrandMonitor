import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import re
from transformers import pipeline
from datasets import load_dataset  

@st.cache_data
def load_data():
    # --- Load Twitter dataset ---
    twitter_df = pd.read_csv("twitter.csv", encoding='latin1', header=None)
    twitter_df.columns = ["polarity", "id", "date", "query", "user", "text"]
    twitter_df["clean_datetime"] = twitter_df["date"].str.extract(r'(\w+ \w+ \d+ \d+:\d+:\d+ \w+ \d{4})')[0]
    twitter_df["clean_datetime"] = pd.to_datetime(twitter_df["clean_datetime"], errors='coerce')
    twitter_df["clean_date"] = twitter_df["clean_datetime"].dt.date
    twitter_df["source"] = "Twitter"

    # --- Load Exorde dataset from Hugging Face ---
    exorde_data = load_dataset("Exorde/exorde-social-media-december-2024-week1", split="train")
    exorde_df = pd.DataFrame(exorde_data)
    exorde_df["user"] = exorde_df.get("username", "unknown")
    exorde_df["text"] = exorde_df.get("text", "")
    exorde_df["clean_datetime"] = pd.to_datetime(exorde_df.get("timestamp", pd.Timestamp.now()), errors='coerce')
    exorde_df["clean_date"] = exorde_df["clean_datetime"].dt.date
    exorde_df["source"] = "Exorde"

    # --- Standardize and Combine ---
    twitter_df = twitter_df[["user", "text", "clean_datetime", "clean_date", "source"]]
    exorde_df = exorde_df[["user", "text", "clean_datetime", "clean_date", "source"]]
    combined_df = pd.concat([twitter_df, exorde_df], ignore_index=True)

    # --- Brand detection ---
    liquor_brands = ["Titos", "Don Julio", "Crown Royal", "Patron", "Casamigos", "Josh Cellars", "Hennessey", "Jameson"]

    def detect_brands(text):
        matches = []
        text = text.lower()
        for brand in liquor_brands:
            brand_pattern = re.escape(brand.lower())
            if re.search(rf'(?<!\w){brand_pattern}(?!\w)', text):
                matches.append(brand)
        return matches

    combined_df["brand_mentioned"] = combined_df["text"].apply(detect_brands)
    combined_df = combined_df[combined_df["brand_mentioned"].apply(lambda x: len(x) > 0)].explode("brand_mentioned")

    return combined_df
