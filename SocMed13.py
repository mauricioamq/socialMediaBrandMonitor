
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import re
from transformers import pipeline

# Load your dataset
@st.cache_data
def load_data():
    df = pd.read_csv("twitter.csv", encoding='latin1', header=None)
    df.columns = ["polarity", "id", "date", "query", "user", "text"]

    df["clean_datetime"] = df["date"].str.extract(r'(\w+ \w+ \d+ \d+:\d+:\d+ \w+ \d{4})')[0]
    df["clean_datetime"] = pd.to_datetime(df["clean_datetime"], errors='coerce')
    df["clean_date"] = df["clean_datetime"].dt.date

    #liquor_brands = ["Titos", "Don Julio", "Crown Royal", "Patron", "Casamigos", "Josh Cellars", "Hennessey", "Jameson"]
    liquor_brands = [
    "TITO'S",
    "DON JULIO",
    "CROWN ROYAL",
    "PATRON",
    "CASAMIGOS",
    "JOSH CELLARS",
    "HENNESSY",
    "JAMESON",
    "BACARDI",
    "JIM BEAM",
    "GREY GOOSE",
    "MAKER'S MARK",
    "JOHNNIE WALKER",
    "SMIRNOFF",
    "FRANZIA",
    "ESPOLON",
    "KETEL ONE",
    "CAPTAIN MORGAN",
    "HORNITOS",
    "SVEDKA",
    "ABSOLUT",
    "BULLEIT",
    "WOODBRIDGE",
    "MEIOMI",
    "VEUVE CLICQUOT",
    "EVAN WILLIAMS",
    "CLASE AZUL",
    "TEREMANA",
    "SUTTER HOME",
    "BUCHANAN'S",
    "BAILEYS",
    "CHATEAU STE. MICHELLE",
    "CAZADORES",
    "WILD TURKEY",
    "KIM CRAWFORD",
    "YELLOW TAIL",
    "D'USSE",
    "MODELO",
    "BOMBAY",
    "MALIBU",
    "CAYMUS VINEYARDS",
    "GRAND MARNIER",
    "JAGERMEISTER",
    "JOSE CUERVO",
    "OLE SMOKY",
    "HIGH NOON",
    "TANQUERAY",
    "THE GLENLIVET",
    "FIREBALL",
    "BAREFOOT"]

    def detect_brands(text):
        matches = []
        text = text.lower()
        for brand in liquor_brands:
            brand_pattern = re.escape(brand.lower())
            if re.search(rf'(?<!\w){brand_pattern}(?!\w)', text):
                matches.append(brand)
        return matches

    df["brand_mentioned"] = df["text"].apply(detect_brands)
    df = df[df["brand_mentioned"].apply(lambda x: len(x) > 0)].explode("brand_mentioned")
    return df

df = load_data()

min_date = df["clean_date"].min()
max_date = df["clean_date"].max()

# Sidebar filter section
st.sidebar.title("Filters")
selected_brand = st.sidebar.selectbox("Choose a brand", sorted(df["brand_mentioned"].unique()))
date_range = st.sidebar.date_input("Select date range", [min_date, max_date], min_value=min_date, max_value=max_date)

# Button-based navigation
st.sidebar.markdown("### Pages")
tab = None
if st.sidebar.button("📝 Tweets Table"):
    tab = "tweets"
elif st.sidebar.button("📈 Trends"):
    tab = "trends"
elif st.sidebar.button("🥧 Sentiment"):
    tab = "sentiment"
elif st.sidebar.button("🧠 AI Summary"):
    tab = "summary"

# Fallback to default view
if not tab:
    tab = "tweets"

# Filtered dataset
filtered_df = df[
    (df["brand_mentioned"] == selected_brand) &
    (df["clean_date"] >= date_range[0]) &
    (df["clean_date"] <= date_range[1])
]

if len(filtered_df) > 0:
    if tab == "tweets":
        st.title("📝 Filtered Tweets")
        st.write(f"Showing filtered tweets for **{selected_brand}** between **{date_range[0]}** and **{date_range[1]}**.")
        st.dataframe(filtered_df[["clean_date", "user", "text"]].reset_index(drop=True))

    elif tab == "trends":
        st.title("📈 Brand Mentions Over Time")
        st.write(f"Showing results for **{selected_brand}** between **{date_range[0]}** and **{date_range[1]}**.")
        trend_data = filtered_df.groupby("clean_date").size()
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.plot(trend_data.index, trend_data.values, marker='o', linestyle='-')
        ax.set_xlabel("Date")
        ax.set_ylabel("Number of Mentions")
        ax.set_title(f"Daily Mentions of {selected_brand}")
        ax.set_xlim([min_date, max_date])
        ax.grid(True)
        plt.xticks(rotation=45)
        st.pyplot(fig)

    elif tab == "sentiment":
        st.title("💬 Sentiment Analysis")
        sentiment_pipeline = pipeline("sentiment-analysis")
        sample_texts = filtered_df["text"].tolist()
        sentiments = sentiment_pipeline(sample_texts, truncation=True)
        filtered_df["Sentiment"] = [s["label"] for s in sentiments]
        sentiment_counts = filtered_df["Sentiment"].value_counts()

        fig2, ax2 = plt.subplots()
        ax2.pie(sentiment_counts.values, labels=sentiment_counts.index, autopct='%1.1f%%', startangle=90)
        ax2.set_title(f"Sentiment Distribution for {selected_brand}")
        st.pyplot(fig2)

    elif tab == "summary":
        st.title("🧠 AI Summary")
        if "Sentiment" not in filtered_df.columns:
            sentiment_pipeline = pipeline("sentiment-analysis")
            sample_texts = filtered_df["text"].tolist()
            sentiments = sentiment_pipeline(sample_texts, truncation=True)
            filtered_df["Sentiment"] = [s["label"] for s in sentiments]

        top_user = filtered_df["user"].value_counts().idxmax()
        total = len(filtered_df)
        sentiment_counts = filtered_df["Sentiment"].value_counts()
        top_sentiment = sentiment_counts.idxmax()
        top_sentiment_count = sentiment_counts.max()
        percent_top = round((top_sentiment_count / total) * 100, 1)

        summary = (
            f"In the selected date range, **{selected_brand}** was mentioned **{total} times**. "
            f"The overall sentiment was mostly **{top_sentiment.lower()}**, with about **{percent_top}%** of tweets being {top_sentiment.lower()}. "
            f"The most active user mentioning this brand was **@{top_user}**."
        )
        st.markdown(summary)

else:
    st.warning("⚠️ No tweets found for that brand in the selected date range. Try another brand or adjust the dates.")
