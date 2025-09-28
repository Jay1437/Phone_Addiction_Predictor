import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier

st.set_page_config(page_title="Addiction Prediction", layout="wide")
st.title("Teen Smartphone Addiction Classifier")

# --- Upload dataset ---
uploaded_file = st.file_uploader("Upload your CSV dataset", type=["csv"])
if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    st.subheader("Raw Dataset")
    st.write(df.head())

    # --- Create binary target ---
    df['Addiction_Class'] = df['Addiction_Level'].apply(lambda x: 1 if x >= 5 else 0)
    st.write("Distribution of classes:")
    st.write(df['Addiction_Class'].value_counts())

    # --- Key features ---
    key_features = ["Age", "Gender", "Daily_Usage_Hours", "Sleep_Hours",
                    "Academic_Performance", "Anxiety_Level", "Self_Esteem"]

    X = df[key_features]
    y = df['Addiction_Class']

    # --- Encode categorical variables ---
    label_encoders = {}
    for col in X.select_dtypes(include=['object']).columns:
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col])
        label_encoders[col] = le

    # --- Scale numeric features ---
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # --- Train/test split ---
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.3, stratify=y, random_state=42
    )

    # --- Define models ---
    models = {
        "Random Forest": RandomForestClassifier(),
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Decision Tree": DecisionTreeClassifier(),
        "KNN": KNeighborsClassifier(),
        "SVM": SVC(probability=True),
        "Neural Network": MLPClassifier(max_iter=1000)
    }

    st.subheader("Model Training & Evaluation")
    results = []
    conf_matrices = {}
    os.makedirs("confusion_matrices", exist_ok=True)

    progress_bar = st.progress(0)
    for i, (name, model) in enumerate(models.items()):
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        results.append({
            "Model": name,
            "Accuracy": accuracy_score(y_test, y_pred),
            "Precision": precision_score(y_test, y_pred),
            "Recall": recall_score(y_test, y_pred),
            "F1 Score": f1_score(y_test, y_pred)
        })

        cm = confusion_matrix(y_test, y_pred)
        conf_matrices[name] = cm

        # Save confusion matrix as image
        fig, ax = plt.subplots()
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        fig.savefig(f"confusion_matrices/{name.replace(' ', '_')}_confusion_matrix.png")
        plt.close(fig)

        progress_bar.progress((i + 1) / len(models))

    results_df = pd.DataFrame(results).sort_values(by="F1 Score", ascending=False).reset_index(drop=True)
    st.subheader("Comparison of Models")
    st.dataframe(results_df)

    best_model_name = results_df.loc[0, "Model"]
    st.write(f"Best Model: **{best_model_name}**")

    # --- Save best model, scaler, encoders ---
    best_model = models[best_model_name]
    best_model.fit(X_scaled, y)  # retrain on full dataset

    joblib.dump(best_model, "best_model.pkl")
    joblib.dump(scaler, "scaler.pkl")
    joblib.dump(label_encoders, "label_encoders.pkl")
    joblib.dump(key_features, "feature_columns.pkl")

    st.success("✅ Best model, scaler, and encoders saved for prediction.")

    # --- Display confusion matrices ---
    st.subheader("Confusion Matrices for All Models")
    for model_name, cm in conf_matrices.items():
        st.write(f"**{model_name}**")
        fig, ax = plt.subplots()
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        st.pyplot(fig)
