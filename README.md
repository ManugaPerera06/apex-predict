# 🏎️ ApexPredict: F1 Race Finish Predictor

A full-stack machine learning application designed to predict the finishing order of Formula 1 Grand Prix races using historical driver performance, qualifying grid positions, and team constructor stats.

## 📌 Project Overview
Predicting race outcomes in Formula 1 requires analyzing multi-variable factors beyond raw engine power. **ApexPredict** uses historical race data from the Ergast F1 World Championship dataset to train machine learning models that evaluate grid positions, constructor strength, and driver standings to forecast final race positions.

The project is executed in two primary phases:
1. **Machine Learning Pipeline:** Data cleaning, feature engineering, and model training in Python using Pandas and Scikit-learn.
2. **Full-Stack Application:** A Flask REST API serving model predictions to an interactive React frontend UI built with Tailwind CSS.

---

## 🛠️ Tech Stack

* **Machine Learning:** Python, Pandas, NumPy, Scikit-learn, Joblib
* **Data Source:** Kaggle F1 World Championship Dataset (1950–Present)
* **Backend Service:** Flask (REST API)
* **Frontend UI:** React, Tailwind CSS

---

## 📁 Repository Structure

```text
apex-predict/
├── data/
│   ├── raw/             # Unzipped historical Kaggle CSV files
│   └── processed/       # Processed datasets ready for model ingestion
├── notebooks/           # Jupyter / Colab notebooks for EDA & training
│   └── f1_model_development.ipynb
├── .gitignore
├── LICENSE
└── README.md
