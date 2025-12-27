# 📦 AI-Powered Supply Chain Demand Forecaster

![Python](https://img.shields.io/badge/Python-3.9-blue) ![PyTorch](https://img.shields.io/badge/AI-PyTorch_LSTM-orange) ![Docker](https://img.shields.io/badge/Deployment-Docker-blue) ![Streamlit](https://img.shields.io/badge/Frontend-Streamlit-red)

## 📖 Executive Summary
In retail operations, stockouts result in **lost revenue**, while overstocking leads to **waste**. This project implements an end-to-end **AI Forecasting System** that predicts future product demand based on historical sales data.

Unlike simple regression models, this system utilizes a **Long Short-Term Memory (LSTM)** Neural Network to capture temporal dependencies and seasonal trends in sales data. The entire application is containerized using **Docker** to ensure platform-agnostic deployment.

---

## 🏗️ Architecture
The system follows a modular **Microservices** pattern:

1.  **Data Ingestion (SQL):** * Synthesizes messy raw data (Sales, Inventory, Product Info).
    * Performs **ETL** (Extract, Transform, Load) using SQL to clean missing values and filter returns.
2.  **Predictive Modeling (PyTorch):**
    * Trains an **LSTM Neural Network** on time-series sequences.
    * Uses `MinMaxScaler` for normalized feature scaling.
3.  **Frontend Application (Streamlit):**
    * Provides an interactive dashboard for Inventory Managers.
    * Visualizes real-time forecasts against historical trends using **Plotly**.
4.  **Deployment (Docker):**
    * Encapsulates the OS, dependencies, and code into a portable container.

---

## 💻 Tech Stack
* **Language:** Python 3.9
* **Database:** SQLite (Simulated Data Warehouse)
* **Machine Learning:** PyTorch (LSTM), Scikit-Learn
* **Data Processing:** Pandas, NumPy
* **Visualization:** Plotly, Streamlit
* **DevOps:** Docker

---

## 🚀 How to Run Locally

### Option A: Using Docker (Recommended)
Run the application in a self-contained environment without installing dependencies.

```bash
# 1. Build the Container
docker build -t supply-chain-app .

# 2. Run the Container
docker run -p 8501:8501 supply-chain-app