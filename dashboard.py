# --- Run with: streamlit run dashboard.py
import streamlit as st
import pandas as pd
import requests
import time
import json
from kafka import KafkaConsumer
import plotly.express as px
from datetime import datetime

# --- Config ---
KAFKA_TOPIC = "malayalam-news"
KAFKA_SERVER = "localhost:9092"
API_URL = "http://127.0.0.1:8000/predict/"

# --- Page Setup ---
st.set_page_config(
    page_title="Real-Time Malayalam Fake News Detection",
    page_icon="📡",
    layout="wide"
)
st.title("📡 Malayalam Fake News Dashboard")

# --- Initialize session state ---
def initialize_state():
    for key in ["total_news", "fake_count", "original_count",
                "processed_news", "history"]:
        if key not in st.session_state:
            if key == "processed_news":
                st.session_state[key] = []
            elif key == "history":
                # store (timestamp, total) for line chart
                st.session_state[key] = []
            else:
                st.session_state[key] = 0
initialize_state()

# --- Kafka Consumer (cached) ---
@st.cache_resource
def get_kafka_consumer(topic, server):
    try:
        consumer = KafkaConsumer(
            topic,
            bootstrap_servers=[server],
            auto_offset_reset="latest",
            value_deserializer=lambda x: json.loads(x.decode("utf-8")),
            consumer_timeout_ms=1000,
        )
        return consumer
    except Exception as e:
        st.error(f"❌ Kafka connection failed: {e}")
        return None

# --- Placeholders ---
col1, col2, col3 = st.columns(3)
total_placeholder    = col1.empty()
fake_placeholder     = col2.empty()
original_placeholder = col3.empty()

# chart row: three charts side-by-side
chart_col1, chart_col2, chart_col3 = st.columns(3)
pie_placeholder   = chart_col1.empty()
bar_placeholder   = chart_col2.empty()
line_placeholder  = chart_col3.empty()

log_placeholder = st.empty()

def update_kpis():
    total_placeholder.metric("Total News Received", st.session_state.total_news)
    fake_placeholder.metric("Fake News 🟥", st.session_state.fake_count)
    original_placeholder.metric("Original News 🟩", st.session_state.original_count)

# Initial KPI display
update_kpis()

# --- Main Loop ---
consumer = get_kafka_consumer(KAFKA_TOPIC, KAFKA_SERVER)

if consumer:
    while True:
        new_messages = False

        for message in consumer:
            new_messages = True
            news_data = message.value
            text_to_predict = news_data.get("text")

            if text_to_predict:
                try:
                    response = requests.post(API_URL, json={"text": text_to_predict})
                    if response.status_code == 200:
                        prediction = response.json()
                        st.session_state.total_news += 1

                        if prediction["prediction"] == "Fake":
                            st.session_state.fake_count += 1
                        else:
                            st.session_state.original_count += 1

                        # store time-series point for line chart
                        st.session_state.history.append({
                            "time": datetime.now().strftime("%H:%M:%S"),
                            "total": st.session_state.total_news
                        })

                        # keep only last 10 predictions
                        st.session_state.processed_news.insert(0, prediction)
                        st.session_state.processed_news = st.session_state.processed_news[:10]
                    else:
                        st.warning(f"API returned status {response.status_code}")
                except requests.exceptions.RequestException as e:
                    st.error(f"API error: {e}")
                    time.sleep(5)

        if new_messages:
            # --- Update KPIs ---
            update_kpis()

            # --- Pie Chart ---
            with pie_placeholder:
                if st.session_state.total_news > 0:
                    pie_data = pd.DataFrame({
                        "Category": ["Fake", "Original"],
                        "Count": [st.session_state.fake_count,
                                  st.session_state.original_count]
                    })
                    fig_pie = px.pie(
                        pie_data,
                        names="Category",
                        values="Count",
                        title="Distribution (Fake vs Original)",
                        color="Category",
                        color_discrete_map={"Fake": "#FF4B4B", "Original": "#28A745"},
                    )
                    st.plotly_chart(fig_pie, use_container_width=True)

            # --- Bar Chart ---
            with bar_placeholder:
                bar_data = pd.DataFrame({
                    "Category": ["Fake", "Original"],
                    "Count": [st.session_state.fake_count,
                              st.session_state.original_count]
                })
                fig_bar = px.bar(
                    bar_data,
                    x="Category",
                    y="Count",
                    title="Cumulative Counts",
                    color="Category",
                    color_discrete_map={"Fake": "#FF4B4B", "Original": "#28A745"},
                    text="Count"
                )
                fig_bar.update_traces(textposition='outside')
                st.plotly_chart(fig_bar, use_container_width=True)

            # --- Line Chart (Total over time) ---
            with line_placeholder:
                if st.session_state.history:
                    hist_df = pd.DataFrame(st.session_state.history)
                    fig_line = px.line(
                        hist_df,
                        x="time",
                        y="total",
                        title="Total News Over Time",
                        markers=True
                    )
                    st.plotly_chart(fig_line, use_container_width=True)

            # --- Update Log ---
            with log_placeholder:
                if st.session_state.processed_news:
                    st.subheader("Recent Predictions Log")
                    df_log = pd.DataFrame(st.session_state.processed_news)
                    st.dataframe(df_log, use_container_width=True)
                else:
                    st.info("No news processed yet.")

        time.sleep(2)
