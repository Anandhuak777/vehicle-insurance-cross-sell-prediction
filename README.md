# Vehicle Insurance Cross-Sell Prediction

An end-to-end machine learning web application that predicts whether existing health insurance policyholders are likely to purchase vehicle insurance, built with Scikit-Learn, Imbalanced-Learn, Streamlit, and optional MySQL logging.

## Project Structure
- `model_training.ipynb` — Exploratory data analysis, IQR outlier capping on `Annual_Premium`, `SMOTE` and `RandomUnderSampler` class balancing, model benchmarking, and `RandomizedSearchCV` hyperparameter tuning.
- `insurance_model_final.pkl` — Serialized Random Forest model, feature order, and premium clipping bounds.
- `app.py` — Interactive Streamlit web interface for real-time predictions with safe offline fallback when MySQL is unavailable.
- `requirements.txt` — Python dependencies required to run the project.

## How to Run Locally

1. **Clone the repository**