import streamlit as st
import pandas as pd
import time
import matplotlib.pyplot as plt
import os

st.set_page_config(page_title="Emotion Dashboard", layout="wide")

st.title("Real-Time Emotion Dashboard")

LOG_FILE = '../data/emotions.csv'

def load_data():
    if not os.path.exists(LOG_FILE):
        return pd.DataFrame(columns=['Timestamp', 'Emotion'])
    try:
        # Read only last 1000 lines to keep it fast
        df = pd.read_csv(LOG_FILE, names=['Timestamp', 'Emotion'], header=0)
        df['Timestamp'] = pd.to_datetime(df['Timestamp'])
        return df
    except Exception as e:
        return pd.DataFrame(columns=['Timestamp', 'Emotion'])

container = st.empty()

while True:
    with container.container():
        df = load_data()
        
        if not df.empty:
            # Filter for last 5 minutes
            now = pd.Timestamp.now()
            five_mins_ago = now - pd.Timedelta(minutes=5)
            df_recent = df[df['Timestamp'] > five_mins_ago]
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader("Last 5 Minutes Distribution")
                if not df_recent.empty:
                    counts = df_recent['Emotion'].value_counts()
                    st.bar_chart(counts)
                else:
                    st.info("No data in last 5 minutes.")

            with col2:
                st.subheader("Historical Trend (All time)")
                if not df.empty:
                    # Simple count plot over time? 
                    # Let's show a pie chart of all time emotions
                    fig, ax = plt.subplots()
                    df['Emotion'].value_counts().plot.pie(ax=ax, autopct='%1.1f%%')
                    st.pyplot(fig)
                else:
                    st.info("No data yet.")
            
            st.subheader("Recent Logs")
            st.dataframe(df.tail(10))
            
        else:
            st.warning("Waiting for data...")

    time.sleep(2)
