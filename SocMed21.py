
import streamlit as st
import pandas as pd
import re
import matplotlib.pyplot as plt
import plotly.express as px
from transformers import pipeline

@st.cache_data
def load_data():
    df = pd.read_csv("twitter.csv", encoding='latin1', header=None)
    df.columns = ["polarity", "id", "date", "query", "user", "text"]
    df["clean_datetime"] = df["date"].str.extract(r'(\w+ \w+ \d+ \d+:\d+:\d+ \w+ \d{4})')[0]
    df["clean_datetime"] = pd.to_datetime(df["clean_datetime"], errors='coerce')
    df["clean_date"] = df["clean_datetime"].dt.date

    liquor_brands = [
        "Titos", "Don Julio", "Crown Royal", "Patron", "Casamigos", "Josh Cellars", "Hennessy", "Jameson",
        "Bacardi", "Jim Beam", "Grey Goose", "Maker's Mark", "Johnnie Walker", "Smirnoff", "Franzia",
        "Espolon", "Ketel One", "Captain Morgan", "Hornitos", "Svedka", "Absolut", "Bulleit", "Woodbridge",
        "Meiomi", "Veuve Clicquot", "Evan Williams", "Clase Azul", "Teremana", "Sutter Home", "Buchanan's",
        "Baileys", "Chateau Ste. Michelle", "Cazadores", "Wild Turkey", "Kim Crawford", "Yellow Tail",
        "D'USSE", "Modelo", "Bombay", "Malibu", "Caymus Vineyards", "Grand Marnier", "Jagemeister",
        "Jose Cuervo", "Ole Smokey", "High Noon", "Tanqueray", "The Glenlivet", "Fireball", "Barefoot"
    ]

    def detect_brands(text):
        matches = []
        text = text.lower()
        for brand in liquor_brands:
            pattern = re.escape(brand.lower())
            if re.search(rf'(?<!\w){pattern}(?!\w)', text):
                matches.append(brand)
        return matches

    df["brand_mentioned"] = df["text"].apply(detect_brands)
    df = df[df["brand_mentioned"].apply(lambda x: len(x) > 0)].explode("brand_mentioned")
    return df

df = load_data()
min_date = df["clean_date"].min()
max_date = df["clean_date"].max()

if "page" not in st.session_state:
    st.session_state.page = "home"

# Sidebar in custom order
with st.sidebar:
    if st.button("🏠 Home"):
        st.session_state.page = "home"

    st.title("Filters")
    st.markdown("**Choose a brand**")
    selected_brand = st.selectbox("", sorted(df["brand_mentioned"].unique()))

    st.markdown("**Select date range**")
    date_range = st.date_input("", [min_date, max_date], min_value=min_date, max_value=max_date)

    st.markdown("---")
    st.markdown("### Navigation")
    if st.button("📝 Tweets Table"):
        st.session_state.page = "tweets"
    if st.button("📈 Trends"):
        st.session_state.page = "trends"
    if st.button("🥧 Sentiment"):
        st.session_state.page = "sentiment"
    if st.button("🧠 AI Summary"):
        st.session_state.page = "summary"

# Filtered data
filtered_df = df[
    (df["brand_mentioned"] == selected_brand) &
    (df["clean_date"] >= date_range[0]) &
    (df["clean_date"] <= date_range[1])
]

tab = st.session_state.page

if tab == "home":
    st.title("🍸 Social Liquor Radar")
    st.markdown("""
    Welcome to **Social Liquor Radar**, your real-time social media listening tool designed for liquor brands.

    This dashboard helps you:
    - 🧠 Analyze social media mentions of popular liquor brands
    - 📊 See which brands are trending in the conversation
    - 💬 Understand public sentiment around each brand
    - 🌍 Explore tweets by time and user insights

    Use the sidebar to filter by brand and date range, and dive into other pages for detailed views.

    Below is a live pie chart showing the **most mentioned liquor brands overall**:
    """)
    brand_counts = df["brand_mentioned"].value_counts().reset_index()
    brand_counts.columns = ["Brand", "Mentions"]
    top_n = st.slider("Show top N brands:", 5, len(brand_counts), 10)

    fig = px.pie(brand_counts.head(top_n), names='Brand', values='Mentions',
                 title=f"Top {top_n} Liquor Brands", hole=0.3)
    fig.update_traces(textinfo='none', hoverinfo='label+percent')
    st.plotly_chart(fig)

elif tab == "tweets":
    st.title("📝 Filtered Tweets")
    st.dataframe(filtered_df[["clean_date", "user", "text"]].reset_index(drop=True))

elif tab == "trends":
    st.title("📈 Brand Mentions Over Time")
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
