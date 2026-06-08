import pandas as pd
import numpy as np
import json
import logging
import random
from datetime import datetime, timedelta

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def load_config(config_path: str = 'config.json') -> dict:
    """Загрузка конфигурации или возврат дефолтных значений / Load config or return default parameters."""
    try:
        with open(config_path, 'r') as f:
            return json.load(f)
    except FileNotFoundError:
        logger.warning(f"Config file {config_path} not found. Using defaults.")
        return {"data_days": 30, "anomaly_count": 15, "output_file": "power_consumption_data.csv"}

def generate_data(days: int, anomaly_count: int, config: dict) -> pd.DataFrame:
    """Генерация синтетического датасета с аномалиями / Generate synthetic dataset with injected anomalies."""
    start_date = datetime(2026, 1, 1)
    periods = days * 24 * 4  # Интервалы по 15 минут / 15-minute intervals
    
    timestamps = [start_date + timedelta(minutes=15 * i) for i in range(periods)]
    df = pd.DataFrame({'timestamp': timestamps})
    
    df['hour'] = df['timestamp'].dt.hour
    df['day_of_week'] = df['timestamp'].dt.dayofweek
    df['is_weekend'] = df['day_of_week'].apply(lambda x: 1 if x >= 5 else 0)
    
    # Моделирование температуры окружающей среды / Environment temperature simulation
    df['temperature'] = 15 + 10 * np.sin(2 * np.pi * (df['hour'] - 6) / 24) + np.random.normal(0, 2, periods)
    
    # Генерация логики базового энергопотребления / Baseline power consumption logic
    base_consumption = 50
    daily_cycle = 15 * np.sin(2 * np.pi * (df['hour'] - 6) / 24)
    weekend_effect = df['is_weekend'].apply(lambda x: -12 if x == 1 else 0)
    weather_effect = np.abs(df['temperature'] - 18) * 0.8
    noise = np.random.normal(0, 3, periods)
    
    df['consumption'] = base_consumption + daily_cycle + weekend_effect + weather_effect + noise
    df['is_anomaly'] = 0
    
    # Искусственный вброс аномалий (пики и просадки) / Synthetic anomaly injection (spikes and drops)
    anomaly_indices = random.sample(range(100, periods - 100), anomaly_count)
    spike_min, spike_max = config.get('spike_range', [30, 50])
    drop_min, drop_max = config.get('drop_range', [30, 40])
    
    n_spikes, n_drops = 0, 0
    for idx in anomaly_indices:
        if random.choice([True, False]):
            df.loc[idx, 'consumption'] += random.uniform(spike_min, spike_max)
            n_spikes += 1
        else:
            df.loc[idx, 'consumption'] -= random.uniform(drop_min, drop_max)
            n_drops += 1
        df.loc[idx, 'is_anomaly'] = 1
        
    contamination = anomaly_count / periods
    logger.info(f"Anomalies injected: {n_spikes} spikes, {n_drops} drops. Contamination: {contamination:.4f}")
    
    config['contamination'] = round(contamination, 6)
    with open('config.json', 'w') as f:
        json.dump(config, f, indent=4)
        
    return df

def main():
    config = load_config()
    df = generate_data(config['data_days'], config['anomaly_count'], config)
    df.to_csv(config['output_file'], index=False)
    logger.info(f"Data saved to {config['output_file']}")

if __name__ == "__main__":
    main()