import pandas as pd
import numpy as np
import json
import time
import random
import os
from datetime import datetime, timedelta

def load_config():
    with open('config.json', 'r') as f:
        return json.load(f)

def generate_single_point(timestamp, config):
    """Имитация получения одной точки с датчика / Simulate receiving a single telemetric data point."""
    hour = timestamp.hour
    day_of_week = timestamp.weekday()
    is_weekend = 1 if day_of_week >= 5 else 0
    
    temperature = 15 + 10 * np.sin(2 * np.pi * (hour - 6) / 24) + np.random.normal(0, 1)
    base_consumption = 50
    daily_cycle = 15 * np.sin(2 * np.pi * (hour - 6) / 24)
    weekend_effect = -12 if is_weekend == 1 else 0
    weather_effect = np.abs(temperature - 18) * 0.8
    noise = np.random.normal(0, 2)
    
    consumption = base_consumption + daily_cycle + weekend_effect + weather_effect + noise
    
    # Случайная генерация LIVE-аномалий (шанс 2%) / Random live anomaly generation (2% probability)
    is_anomaly = 0
    if random.random() < 0.02:
        is_anomaly = 1
        if random.choice([True, False]):
            consumption += random.uniform(*config.get('spike_range', [30, 50]))
        else:
            consumption -= random.uniform(*config.get('drop_range', [30, 40]))
            
    return {
        "timestamp": timestamp.strftime('%Y-%m-%d %H:%M:%S'),
        "consumption": round(consumption, 2),
        "temperature": round(temperature, 1),
        "is_weekend": is_weekend,
        "is_anomaly": is_anomaly
    }

def main():
    config = load_config()
    file_path = config['output_file']
    
    # Генерация предыстории при отсутствии файла / Generate historical backlog if file missing
    if not os.path.exists(file_path):
        print("Создание исторической базы данных / Initializing database...")
        start_time = datetime.now() - timedelta(days=5)
        data = []
        for i in range(5 * 24 * 4):
            t = start_time + timedelta(minutes=15 * i)
            data.append(generate_single_point(t, config))
        pd.DataFrame(data).to_csv(file_path, index=False)
        current_time = start_time + timedelta(minutes=15 * (5 * 24 * 4))
    else:
        df_existing = pd.read_csv(file_path)
        current_time = datetime.strptime(df_existing['timestamp'].iloc[-1], '%Y-%m-%d %H:%M:%S')
    
    print("Запуск LIVE-потока датчиков. / Sensor LIVE stream initialized. Press Ctrl+C to stop.")
    
    # Бесконечный цикл отправки телеметрии / Continuous streaming loop
    while True:
        current_time += timedelta(minutes=15)
        new_point = generate_single_point(current_time, config)
        
        df_new = pd.DataFrame([new_point])
        df_new.to_csv(file_path, mode='a', header=False, index=False)
        
        print(f"[{datetime.now().strftime('%H:%M:%S')}] Датчик отправил: {new_point['timestamp']} | Потребление: {new_point['consumption']} кВт")
        time.sleep(3)

if __name__ == "__main__":
    main()