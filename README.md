# 💳 Credit Card Fraud Detection Dashboard

A machine learning-based interactive dashboard to detect fraudulent credit card transactions and analyze the performance of various classification models.

## Features

- **Data Overview**: Preview the transaction dataset, including total, fraudulent, and legitimate transaction counts.
- **Visual Analysis**: Explore the distribution of transaction amounts, fraud proportions, and feature correlations.
- **Model Performance**: Compare multiple machine learning models:
  - Logistic Regression
  - Decision Tree
  - Random Forest
  - Neural Network (MLP)
  - Isolation Forest
  
  The dashboard displays Accuracy, Precision, Recall, F1 Score, Confusion Matrix, and Feature Importance.
- **Real-Time Monitoring Simulation**: Simulates a live stream of incoming credit card transactions, processing them through the best-performing model (Random Forest) and generating alerts for detected anomalies.

## Setup & Installation

1. Ensure your dataset is located at `dataset/creditcard.csv`.
2. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Run the Streamlit application:
   ```bash
   streamlit run app.py
   ```

## Technologies Used
- **Streamlit**: Interactive web interface.
- **Scikit-Learn**: Machine learning models and evaluation metrics.
- **Pandas & NumPy**: Data manipulation.
- **Matplotlib, Seaborn, Plotly**: Data visualization.
