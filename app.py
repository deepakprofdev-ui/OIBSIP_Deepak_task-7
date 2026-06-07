import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.neural_network import MLPClassifier
import time
import numpy as np

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# =====================================================
# PAGE CONFIG
# =====================================================

st.set_page_config(
    page_title="Fraud Detection Dashboard",
    page_icon="💳",
    layout="wide"
)

st.title("💳 Credit Card Fraud Detection Dashboard")

st.markdown(
    "Machine Learning based Fraud Detection using Credit Card Transactions"
)

# =====================================================
# LOAD DATA
# =====================================================

@st.cache_data
def load_data():
    return pd.read_csv("dataset/creditcard.csv")

try:
    df = load_data()
except Exception as e:
    st.error(f"Dataset Error: {e}")
    st.stop()

# =====================================================
# DATA PREPARATION
# =====================================================

X = df.drop("Class", axis=1)
y = df["Class"]

# Scale Amount

scaler = StandardScaler()

X["Amount"] = scaler.fit_transform(
    X["Amount"].values.reshape(-1, 1)
)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# =====================================================
# MODELS
# =====================================================

# Logistic Regression

lr = LogisticRegression(max_iter=1000)

lr.fit(X_train, y_train)

lr_pred = lr.predict(X_test)

# Decision Tree

dt = DecisionTreeClassifier(random_state=42)

dt.fit(X_train, y_train)

dt_pred = dt.predict(X_test)

# Random Forest

rf = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

rf.fit(X_train, y_train)

rf_pred = rf.predict(X_test)

# Neural Network

mlp = MLPClassifier(hidden_layer_sizes=(16,), max_iter=100, random_state=42)
mlp.fit(X_train, y_train)
mlp_pred = mlp.predict(X_test)

# Isolation Forest (Anomaly Detection)

iso = IsolationForest(contamination=0.0017, random_state=42)
iso.fit(X_train)
iso_pred = iso.predict(X_test)
# Map -1 (anomaly) to 1 (fraud) and 1 (normal) to 0 (legitimate)
iso_pred = np.where(iso_pred == -1, 1, 0)

# =====================================================
# RESULTS TABLE
# =====================================================

results = pd.DataFrame({
    "Model": [
        "Logistic Regression",
        "Decision Tree",
        "Random Forest",
        "Neural Network",
        "Isolation Forest"
    ],
    "Accuracy": [
        accuracy_score(y_test, lr_pred),
        accuracy_score(y_test, dt_pred),
        accuracy_score(y_test, rf_pred),
        accuracy_score(y_test, mlp_pred),
        accuracy_score(y_test, iso_pred)
    ],
    "Precision": [
        precision_score(y_test, lr_pred, zero_division=0),
        precision_score(y_test, dt_pred, zero_division=0),
        precision_score(y_test, rf_pred, zero_division=0),
        precision_score(y_test, mlp_pred, zero_division=0),
        precision_score(y_test, iso_pred, zero_division=0)
    ],
    "Recall": [
        recall_score(y_test, lr_pred),
        recall_score(y_test, dt_pred),
        recall_score(y_test, rf_pred),
        recall_score(y_test, mlp_pred),
        recall_score(y_test, iso_pred)
    ],
    "F1 Score": [
        f1_score(y_test, lr_pred),
        f1_score(y_test, dt_pred),
        f1_score(y_test, rf_pred),
        f1_score(y_test, mlp_pred),
        f1_score(y_test, iso_pred)
    ]
})

best_model = results.loc[
    results["F1 Score"].idxmax(),
    "Model"
]

# =====================================================
# RANDOM FOREST ANALYSIS
# =====================================================

cm = confusion_matrix(
    y_test,
    rf_pred
)

importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": rf.feature_importances_
})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

# =====================================================
# TABS
# =====================================================

tab1, tab2, tab3, tab4 = st.tabs([
    "📊 Data Overview",
    "📈 Visual Analysis",
    "🤖 Model Performance",
    "⏱️ Real-Time Monitoring"
])

# =====================================================
# TAB 1
# =====================================================

with tab1:

    fraud_count = df["Class"].sum()

    legit_count = len(df) - fraud_count

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Total Transactions",
        f"{len(df):,}"
    )

    col2.metric(
        "Fraud Transactions",
        f"{fraud_count:,}"
    )

    col3.metric(
        "Legitimate Transactions",
        f"{legit_count:,}"
    )

    st.subheader("Dataset Preview")

    st.dataframe(df.head())

    st.subheader("Statistical Summary")

    st.dataframe(df.describe())

# =====================================================
# TAB 2
# =====================================================

with tab2:

    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Fraud Distribution")
        fraud_data = df["Class"].value_counts()
        fig1 = px.pie(
            values=fraud_data.values,
            names=["Legitimate", "Fraud"],
            hole=0.4,
            height=350
        )
        st.plotly_chart(fig1, use_container_width=True)
        
        st.subheader("Fraud vs Amount")
        fig3, ax3 = plt.subplots(figsize=(5,3))
        sns.boxplot(
            x="Class",
            y="Amount",
            data=df,
            ax=ax3
        )
        st.pyplot(fig3)

    with col2:
        st.subheader("Transaction Amount Distribution")
        fig2, ax2 = plt.subplots(figsize=(5,3))
        sns.histplot(
            df["Amount"],
            bins=50,
            kde=True,
            ax=ax2
        )
        st.pyplot(fig2)

        st.subheader("Correlation Heatmap")
        fig4, ax4 = plt.subplots(figsize=(6,4))
        sns.heatmap(
            df.corr(),
            cmap="coolwarm",
            ax=ax4
        )
        st.pyplot(fig4)

# =====================================================
# TAB 3
# =====================================================

with tab3:

    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Model Comparison")
        st.dataframe(results)
        
        st.success(f"🏆 Best Model: {best_model}")
        
        st.subheader("Classification Report")
        st.text(
            classification_report(
                y_test,
                rf_pred
            )
        )

    with col2:
        st.subheader("F1 Score Comparison")
        fig5 = px.bar(
            results,
            x="Model",
            y="F1 Score",
            color="Model",
            text="F1 Score",
            height=350
        )
        st.plotly_chart(fig5, use_container_width=True)

        st.subheader("Random Forest Confusion Matrix")
        fig6, ax6 = plt.subplots(figsize=(4,3))
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            ax=ax6
        )
        st.pyplot(fig6)

    st.subheader("Feature Importance")
    col3, col4 = st.columns(2)
    
    with col3:
        st.dataframe(importance.head(15))
        
    with col4:
        fig7 = px.bar(
            importance.head(15),
            x="Importance",
            y="Feature",
            orientation="h",
            height=400
        )
        st.plotly_chart(fig7, use_container_width=True)

# =====================================================
# TAB 4 - REAL-TIME MONITORING
# =====================================================

with tab4:

    st.subheader("Live Transaction Monitoring Simulation")
    st.markdown("Simulating a real-time stream of incoming credit card transactions.")
    
    if st.button("Start Live Stream"):
        
        stream_container = st.empty()
        alert_container = st.empty()
        
        # Expander (dropdown) to log detected fraud transactions
        with st.expander("🚨 Detected Fraud Transactions Dropdown", expanded=True):
            fraud_log_placeholder = st.empty()
            fraud_log_placeholder.info("No frauds detected yet...")
        
        # Mix frauds and legitimate transactions to make 1000 total (200 frauds, 800 legits)
        frauds = df[df["Class"] == 1].sample(n=200, random_state=np.random.RandomState(), replace=True)
        legits = df[df["Class"] == 0].sample(n=800, random_state=np.random.RandomState())
        
        # Combine and shuffle
        stream_data = pd.concat([legits, frauds]).sample(frac=1, random_state=np.random.RandomState()).reset_index(drop=True)
        
        st.write("Streaming 1000 transactions (Expected Time: 5 minutes)...")
        
        # We will use a progress bar
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        detected_frauds = []
        
        for index, row in stream_data.iterrows():
            with stream_container.container():
                
                col1, col2 = st.columns([2, 1])
                
                with col1:
                    st.write(f"**Transaction ID: #{index + 1000}**")
                    display_cols = ["Time", "Amount", "V1", "V2", "V3"]
                    st.dataframe(pd.DataFrame([row])[display_cols])
                
                # Preprocess
                x_stream = pd.DataFrame([row]).drop("Class", axis=1)
                x_stream["Amount"] = scaler.transform(x_stream["Amount"].values.reshape(-1, 1))
                x_stream = x_stream[X.columns]
                
                # Predict with best model (Random Forest)
                pred = rf.predict(x_stream)[0]
                
                with col2:
                    st.write("**Prediction:**")
                    if pred == 1:
                        st.error("🚨 FRAUD DETECTED")
                        alert_container.error(f"Alert: Transaction #{index + 1000} flagged as FRAUDULENT.")
                        
                        # Add to the fraud log dropdown
                        fraud_record = row[display_cols].to_dict()
                        fraud_record["Transaction ID"] = f"#{index + 1000}"
                        detected_frauds.append(fraud_record)
                        
                        # Update the expander table
                        cols = ["Transaction ID"] + display_cols
                        fraud_log_placeholder.dataframe(pd.DataFrame(detected_frauds)[cols])
                        
                    else:
                        st.success("✅ LEGITIMATE")
                
            progress_bar.progress((index + 1) / 1000)
            status_text.text(f"Processed {index + 1} of 1000 transactions")
            
            time.sleep(0.3)
            
        st.info("Simulation Complete.")