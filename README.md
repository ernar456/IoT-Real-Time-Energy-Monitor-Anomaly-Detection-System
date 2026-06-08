# ⚡ IoT Real-Time Energy Monitor & Anomaly Detection System

An end-to-end predictive analysis, live-monitoring, and machine learning system for electrical substation power consumption anomaly detection. Designed to simulate and monitor industrial telemetry.

## 🚀 Core Features
* **Data Simulation (`data_generator.py`):** Generates long-term historical 15-minute interval datasets considering daily cycles, ambient temperature effects, and weekend industrial patterns.
* **Batch ML Detection (`anomaly_detector.py`):** Utilizes an unsupervised *Isolation Forest* algorithm to isolate unexpected load drops and structural power spikes.
* **Live IoT Streaming (`stream_generator.py`):** Simulates a live telemetric stream updating data entries dynamically to mimic realistic grid tracking.
* **Real-time Dashboard & Forecasting (`app.py`):** A interactive *Streamlit* application using *Holt-Winters Exponential Smoothing* to predict future consumption trends, compute current model deviations, and spot grid instability in real-time.
* **Instant Incident Notification:** Fully integrated with the Telegram Bot API to automatically alert response teams when technical constraints are violated.

## 🛠️ Technology Stack
* **Core:** Python 3.10+
* **Data Science:** Pandas, NumPy, Statsmodels
* **Machine Learning:** Scikit-Learn, Joblib
* **Data Visualization:** Plotly (Interactive), Streamlit (Web Dashboard)
* **Integrations:** Requests (Telegram Bot API)

## 📦 System Architecture & Setup

### 1. Installation
Clone this repository and install all required modules:
```bash
git clone [https://github.com/your_username/your_repository_name.git](https://github.com/your_username/your_repository_name.git)
cd your_repository_name
pip install pandas numpy scikit-learn joblib plotly streamlit statsmodels requests