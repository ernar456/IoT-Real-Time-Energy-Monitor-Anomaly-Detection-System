import pandas as pd
import numpy as np
import json
import logging
import os
import joblib
from sklearn.ensemble import IsolationForest
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix
import plotly.graph_objects as go

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def load_config(config_path: str = 'config.json') -> dict:
    """Загрузка конфигурации JSON / Load JSON configuration file."""
    with open(config_path, 'r') as f:
        return json.load(f)

def feature_engineering(df: pd.DataFrame, rolling_window: int) -> pd.DataFrame:
    """Генерация скользящих статистических признаков / Generate rolling statistical features."""
    df = df.copy()
    df['rolling_mean'] = df['consumption'].rolling(window=rolling_window, min_periods=1).mean()
    df['rolling_std'] = df['consumption'].rolling(window=rolling_window, min_periods=1).std().fillna(0)
    return df

def load_or_train_model(X: pd.DataFrame, contamination: float, random_state: int, model_file: str, retrain: bool = False):
    """Загрузка или обучение модели Isolation Forest / Load existing or train a new Isolation Forest model."""
    if os.path.exists(model_file) and not retrain:
        logger.info(f"Loading existing model from {model_file}")
        return joblib.load(model_file)
    
    logger.info("Training a new Isolation Forest model...")
    model = IsolationForest(contamination=contamination, random_state=random_state, n_estimators=100)
    model.fit(X)
    joblib.dump(model, model_file)
    return model

def predict(model, X: pd.DataFrame) -> np.ndarray:
    """Бинарная детекция: 1 — аномалия, 0 — норма / Anomaly prediction: 1 for anomaly, 0 for normal."""
    preds = model.predict(X)
    return np.where(preds == -1, 1, 0)

def evaluate_model(y_true, y_pred):
    """Расчет и вывод метрик эффективности / Calculate and log model performance metrics."""
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    cm = confusion_matrix(y_true, y_pred)
    
    logger.info("=== Model Performance Metrics ===")
    logger.info(f"Precision: {precision:.4f}")
    logger.info(f"Recall:    {recall:.4f}")
    logger.info(f"F1-Score:  {f1:.4f}")
    logger.info(f"Confusion Matrix:\n{cm}")

def plot_results_plotly(df: pd.DataFrame, html_file: str):
    """Генерация интерактивного HTML-графика Plotly / Generate interactive Plotly HTML chart."""
    fig = go.Figure()

    # Линия энергопотребления / Power consumption time series
    fig.add_trace(go.Scatter(
        x=df['timestamp'], y=df['consumption'],
        mode='lines', name='Power Consumption',
        line=dict(color='royalblue', width=1.5),
        hovertemplate='<b>Time:</b> %{x}<br><b>Usage:</b> %{y:.2f} kW<br><b>Temp:</b> %{customdata:.1f}°C',
        customdata=df['temperature']
    ))

    # Слой выявленных аномалий / Detected anomalies overlay
    anomalies = df[df['is_anomaly_detected'] == 1]
    fig.add_trace(go.Scatter(
        x=anomalies['timestamp'], y=anomalies['consumption'],
        mode='markers', name='Detected Anomaly',
        marker=dict(color='crimson', size=8, symbol='circle-open', line=dict(width=2)),
        hovertemplate='<b>ANOMALY</b><br>Time: %{x}<br>Usage: %{y:.2f} kW'
    ))

    fig.update_layout(
        title='Power Consumption & Anomaly Detection (Interactive)',
        xaxis_title='Timestamp',
        yaxis_title='Consumption (kW)',
        hovermode='closest',
        template='plotly_white'
    )
    
    fig.write_html(html_file)
    logger.info(f"Interactive dashboard saved to {html_file}")

def main():
    config = load_config()
    input_file = config['output_file']
    
    if not os.path.exists(input_file):
        logger.error(f"File {input_file} not found. Run data_generator.py first.")
        return

    df = pd.read_csv(input_file)
    df = feature_engineering(df, rolling_window=config['rolling_window'])
    
    X = df[config['features']]
    model = load_or_train_model(
        X, config['contamination'], config['model_random_state'], config['model_file'], retrain=True
    )
    
    df['is_anomaly_detected'] = predict(model, X)
    
    if 'is_anomaly' in df.columns:
        evaluate_model(df['is_anomaly'], df['is_anomaly_detected'])
        
    plot_results_plotly(df, config.get('html_plot_file', 'anomaly_detection_interactive.html'))
    df.to_csv(config['results_file'], index=False)

if __name__ == "__main__":
    main()