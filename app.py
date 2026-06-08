import time
import streamlit as st
import pandas as pd
import numpy as np
import json
import requests
import plotly.graph_objects as go
from statsmodels.tsa.holtwinters import ExponentialSmoothing
import os

# Настройка страницы / Page configuration
st.set_page_config(page_title="IoT Energy Stream", layout="wide")

def send_telegram_alert(message, config):
    """Отправка уведомлений диспетчеру в Telegram / Send alerts to Telegram bot."""
    token = config.get('telegram_token')
    chat_id = config.get('telegram_chat_id')
    if not token or not chat_id or "ТВОЙ_" in token:
        return
    
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    try:
        requests.post(url, json={"chat_id": chat_id, "text": message}, timeout=3)
    except Exception as e:
        print(f"Telegram API Error: {e}")

@st.cache_data(ttl=2)
def load_and_predict():
    """Загрузка данных и краткосрочный прогноз (Holt-Winters) / Load data and run Holt-Winters forecast."""
    with open('config.json', 'r') as f:
        config = json.load(f)
        
    if not os.path.exists(config['output_file']):
        return None, config
        
    df = pd.read_csv(config['output_file'])
    if len(df) < 10:
        return None, config
        
    df_window = df.tail(200).copy().reset_index(drop=True)
    train_data = df_window['consumption'].iloc[:-1]
    
    # Защита от пустых значений (обновленный синтаксис) / Handle missing values (updated syntax)
    train_data = train_data.ffill().fillna(50.0)
    
    prediction = None
    try:
        # Сезонная модель при наличии данных за сутки / Seasonal model if > 24h data available
        if len(train_data) > 96:
            model = ExponentialSmoothing(train_data, seasonal='add', seasonal_periods=96).fit()
            prediction = model.forecast(1).iloc[0]
    except Exception as e:
        print(f"Model fallback triggered due to: {e}")
        
    # Резервный фолбэк: среднее за последний час / Fallback: last hour average
    if prediction is None or pd.isna(prediction):
        prediction = train_data.tail(4).mean()
        if pd.isna(prediction):
            prediction = 50.0
            
    last_idx = df_window.index[-1]
    actual = df_window.loc[last_idx, 'consumption']
    
    df_window.loc[last_idx, 'predicted_consumption'] = prediction
    df_window['deviation'] = np.abs(df_window['consumption'] - df_window['predicted_consumption'])
    
    # Фиксация критического отклонения / Real-time deviation threshold check
    threshold = config.get('prediction_threshold', 15.0)
    is_anomaly = 1 if df_window.loc[last_idx, 'deviation'] > threshold else 0
    df_window.loc[last_idx, 'detected_by_model'] = is_anomaly
    
    if is_anomaly == 1:
        alert_key = f"alert_{df_window.loc[last_idx, 'timestamp']}"
        if alert_key not in st.session_state:
            st.session_state[alert_key] = True
            msg = f"🚨 ANOMALY DETECTED!\nTime: {df_window.loc[last_idx, 'timestamp']}\nActual: {actual} kW\nExpected: {round(prediction, 2)} kW"
            send_telegram_alert(msg, config)
            
    return df_window, config

# --- ИНТЕРФЕЙС STREAMLIT (НА АНГЛИЙСКОМ) / STREAMLIT UI (ENGLISH) ---
st.title("⚡ Real-Time Energy Consumption Monitoring & Forecasting")
st.write("Predictive analytics system for the «Ozenenergomunai» substation")

df_plot, config = load_and_predict()

if df_plot is None or df_plot.empty:
    st.info("Waiting for sensor data... Please run `stream_generator.py` in another terminal window.")
else:
    # Метрики верхнего уровня / Top-level metrics
    last_row = df_plot.iloc[-1]
    col1, col2, col3 = st.columns(3)
    col1.metric("Current Consumption", f"{last_row['consumption']} kW")
    col2.metric("Model Forecast", f"{round(last_row.get('predicted_consumption', 0), 2)} kW")
    
    # Статус системы / Grid status
    status = "🚨 CRITICAL DEVIATION" if last_row.get('detected_by_model', 0) == 1 else "✅ STABLE"
    col3.metric("System Status", status)
    
    # Интерактивный график Plotly / Interactive Plotly chart
    fig = go.Figure()
    
    # Линия реальных данных / Actual usage line
    fig.add_trace(go.Scatter(
        x=df_plot['timestamp'], y=df_plot['consumption'], 
        mode='lines', name='Actual Consumption', 
        line=dict(color='blue')
    ))
    
    # Исторический тренировочный интервал / Historical training data line
    fig.add_trace(go.Scatter(
        x=df_plot['timestamp'].iloc[:-1], y=df_plot['consumption'].iloc[:-1], 
        mode='lines', name='Training Data', 
        line=dict(color='gray', dash='dash')
    ))
    
    # Точка предсказания модели / Next step model prediction point
    fig.add_trace(go.Scatter(
        x=[last_row['timestamp']], y=[last_row.get('predicted_consumption')], 
        mode='markers+text', name='Model Forecast', 
        marker=dict(color='orange', size=12, symbol='x')
    ))
    
    # Выделение аномалий / Highlighted anomalies overlay
    anomalies = df_plot[df_plot['detected_by_model'] == 1]
    if not anomalies.empty:
        fig.add_trace(go.Scatter(
            x=anomalies['timestamp'], y=anomalies['consumption'], 
            mode='markers', name='⚠️ Grid Anomaly', 
            marker=dict(color='red', size=12, symbol='triangle-up')
        ))
        
    fig.update_layout(
        height=500, 
        template="plotly_white", 
        xaxis_title="Timestamp", 
        yaxis_title="Consumption (kW)"
    )
    st.plotly_chart(fig, use_container_width=True)
    
    # Логи последних событий / Event log table
    st.subheader("Recent System Events")
    
    # Переименовываем колонки для вывода на веб-страницу / Rename columns for clean UI display
    df_display = df_plot[['timestamp', 'consumption', 'temperature', 'deviation', 'detected_by_model']].tail(10).copy()
    df_display.columns = ['Timestamp', 'Consumption (kW)', 'Temperature (°C)', 'Deviation', 'Anomaly Detected']
    
    st.dataframe(df_display)
    
    # Авто-обновление страницы каждые 3 секунды / Auto-refresh every 3 seconds
    time.sleep(3)
    st.rerun()