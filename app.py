import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix
from sklearn.datasets import load_iris

# Page configuration
st.set_page_config(
    page_title="Iris Species Classifier App",
    page_icon="🌸",
    layout="wide"
)

# Species mapping
SPECIES_MAP = {
    0: "Iris Setosa",
    1: "Iris Versicolor",
    2: "Iris Virginica"
}

FEATURE_COLS = [
    "sepal length (cm)",
    "sepal width (cm)",
    "petal length (cm)",
    "petal width (cm)"
]

@st.cache_data
def load_sample_iris():
    iris = load_iris(as_frame=True)
    df = iris.frame.copy()
    return df

# Sidebar - Data Upload & Settings
st.sidebar.title("🌸 Configuration")
st.sidebar.markdown("Upload your dataset or use the built-in Iris dataset to get started.")

uploaded_file = st.sidebar.file_uploader("Upload CSV file", type=["csv"])
use_sample = st.sidebar.checkbox("Use built-in Iris dataset", value=(uploaded_file is None))

st.sidebar.markdown("---")
st.sidebar.subheader("Model Settings")
test_size = st.sidebar.slider("Test Split Size", min_value=0.1, max_value=0.5, value=0.33, step=0.05)
random_state = st.sidebar.number_input("Random State", min_value=0, max_value=100, value=42, step=1)
dt_max_depth = st.sidebar.slider("Decision Tree Max Depth", min_value=1, max_value=10, value=3, step=1)
knn_neighbors = st.sidebar.slider("KNN Number of Neighbors (K)", min_value=1, max_value=15, value=5, step=1)

# Main Title
st.title("🌸 Iris Flower Classification Studio")
st.markdown(
    "Welcome! This no-code application lets you explore the data, train **3 Machine Learning algorithms** "
    "(**Decision Tree**, **Logistic Regression**, and **K-Nearest Neighbors**), compare their performance, "
    "and predict the species of new flowers with just a few clicks."
)

# Load Data
df = None
if uploaded_file is not None:
    try:
        df = pd.read_csv(uploaded_file)
        st.sidebar.success("File uploaded successfully!")
    except Exception as e:
        st.sidebar.error(f"Error reading file: {e}")
elif use_sample:
    df = load_sample_iris()

if df is None:
    st.info("👈 Please upload a CSV file or check **'Use built-in Iris dataset'** in the sidebar to begin.")
    st.stop()

# Validate columns
required_cols = FEATURE_COLS + ["target"]
missing_cols = [col for col in required_cols if col not in df.columns]

if missing_cols:
    st.error(
        f"The uploaded dataset is missing required columns: `{missing_cols}`. "
        f"Expected columns: `{required_cols}`."
    )
    st.stop()

# Handle missing values automatically if any exist
if df.isnull().sum().sum() > 0:
    st.warning("Missing values detected in the dataset. Rows with missing values have been automatically dropped.")
    df = df.dropna()

# Prepare Features and Target
X = df[FEATURE_COLS]
y = df["target"]

# Train/Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=test_size, random_state=int(random_state)
)

# Standardize features (used for Logistic Regression and KNN as in the notebook)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Train the 3 Models
models = {}
predictions = {}
metrics_list = []

# 1. Decision Tree
dt_model = DecisionTreeClassifier(criterion="entropy", max_depth=dt_max_depth, random_state=0)
dt_model.fit(X_train, y_train)
dt_pred = dt_model.predict(X_test)
models["Decision Tree"] = dt_model
predictions["Decision Tree"] = dt_pred

# 2. Logistic Regression
lr_model = LogisticRegression(random_state=int(random_state))
lr_model.fit(X_train_scaled, y_train)
lr_pred = lr_model.predict(X_test_scaled)
models["Logistic Regression"] = lr_model
predictions["Logistic Regression"] = lr_pred

# 3. K-Nearest Neighbors (KNN)
knn_model = KNeighborsClassifier(n_neighbors=knn_neighbors)
knn_model.fit(X_train_scaled, y_train)
knn_pred = knn_model.predict(X_test_scaled)
models["K-Nearest Neighbors (KNN)"] = knn_model
predictions["K-Nearest Neighbors (KNN)"] = knn_pred

# Compute Metrics
for name, y_pred in predictions.items():
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average="weighted", zero_division=0)
    rec = recall_score(y_test, y_pred, average="weighted", zero_division=0)
    metrics_list.append({
        "Algorithm": name,
        "Accuracy": round(acc, 4),
        "Precision (Weighted)": round(prec, 4),
        "Recall (Weighted)": round(rec, 4)
    })

metrics_df = pd.DataFrame(metrics_list)

# App Tabs
tab1, tab2, tab3 = st.tabs([
    "📊 1. Data Exploration",
    "🤖 2. Train & Evaluate Models",
    "🔮 3. Predict New Flower"
])

# --- TAB 1: DATA EXPLORATION ---
with tab1:
    st.header("Dataset Overview & Exploratory Analysis")
    
    col1, col2, col3 = st.columns(3)
    col1.metric("Total Samples", len(df))
    col2.metric("Training Samples", len(X_train))
    col3.metric("Testing Samples", len(X_test))

    st.subheader("Data Preview")
    preview_df = df.copy()
    preview_df["Species Name"] = preview_df["target"].map(SPECIES_MAP).fillna(preview_df["target"])
    st.dataframe(preview_df.head(10), use_container_width=True)

    col_left, col_right = st.columns(2)
    
    with col_left:
        st.subheader("Summary Statistics")
        st.dataframe(df.describe().round(2), use_container_width=True)
        
        st.subheader("Missing Values Check")
        null_df = df.isnull().sum().reset_index()
        null_df.columns = ["Column", "Missing Values"]
        st.dataframe(null_df, use_container_width=True, hide_index=True)

    with col_right:
        st.subheader("Feature Correlation Heatmap")
        fig_corr, ax_corr = plt.subplots(figsize=(6, 4.5))
        corr = df[FEATURE_COLS].corr()
        sns.heatmap(corr, annot=True, fmt=".2f", cmap="viridis", ax=ax_corr)
        st.pyplot(fig_corr)

    st.subheader("Class Distribution")
    class_counts = preview_df["Species Name"].value_counts().reset_index()
    class_counts.columns = ["Species", "Count"]
    st.bar_chart(class_counts.set_index("Species"))

# --- TAB 2: MODEL TRAINING & EVALUATION ---
with tab2:
    st.header("Model Performance Comparison")
    st.markdown("All three models are trained automatically on your dataset and evaluated on the test split.")

    st.dataframe(
        metrics_df.style.highlight_max(
            subset=["Accuracy", "Precision (Weighted)", "Recall (Weighted)"],
            color="#d1e7dd"
        ),
        use_container_width=True,
        hide_index=True
    )

    st.subheader("Confusion Matrices")
    cm_cols = st.columns(3)
    class_labels = [SPECIES_MAP.get(i, str(i)) for i in sorted(y.unique())]

    for idx, (name, y_pred) in enumerate(predictions.items()):
        with cm_cols[idx]:
            st.markdown(f"**{name}**")
            cm = confusion_matrix(y_test, y_pred)
            fig_cm, ax_cm = plt.subplots(figsize=(4, 3.5))
            sns.heatmap(
                cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=class_labels, yticklabels=class_labels,
                cbar=False, ax=ax_cm
            )
            ax_cm.set_xlabel("Predicted")
            ax_cm.set_ylabel("Actual")
            st.pyplot(fig_cm)

    st.markdown("---")
    st.subheader("🌳 Decision Tree Structure Visualization")
    fig_tree, ax_tree = plt.subplots(figsize=(14, 6))
    plot_tree(
        dt_model,
        feature_names=FEATURE_COLS,
        class_names=class_labels,
        filled=True,
        rounded=True,
        ax=ax_tree
    )
    st.pyplot(fig_tree)

# --- TAB 3: PREDICT NEW SAMPLES ---
with tab3:
    st.header("Predict Species for New Flower Measurements")
    st.markdown("Adjust the sliders or enter the measurements below and click **Predict Species**.")

    with st.form("prediction_form"):
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            sepal_length = st.number_input("Sepal Length (cm)", min_value=0.0, max_value=15.0, value=5.1, step=0.1)
        with c2:
            sepal_width = st.number_input("Sepal Width (cm)", min_value=0.0, max_value=15.0, value=3.5, step=0.1)
        with c3:
            petal_length = st.number_input("Petal Length (cm)", min_value=0.0, max_value=15.0, value=1.4, step=0.1)
        with c4:
            petal_width = st.number_input("Petal Width (cm)", min_value=0.0, max_value=15.0, value=0.2, step=0.1)

        selected_algo = st.selectbox(
            "Choose Algorithm for Prediction",
            ["All Algorithms (Compare)", "Decision Tree", "Logistic Regression", "K-Nearest Neighbors (KNN)"]
        )
        submit_btn = st.form_submit_button("🔍 Predict Species", use_container_width=True)

    if submit_btn:
        sample_df = pd.DataFrame(
            [[sepal_length, sepal_width, petal_length, petal_width]],
            columns=FEATURE_COLS
        )
        sample_scaled = scaler.transform(sample_df)

        st.subheader("Prediction Results")

        def get_prediction_row(algo_name):
            if algo_name == "Decision Tree":
                pred_idx = dt_model.predict(sample_df)[0]
                probs = dt_model.predict_proba(sample_df)[0]
            elif algo_name == "Logistic Regression":
                pred_idx = lr_model.predict(sample_scaled)[0]
                probs = lr_model.predict_proba(sample_scaled)[0]
            else:
                pred_idx = knn_model.predict(sample_scaled)[0]
                probs = knn_model.predict_proba(sample_scaled)[0]

            species_name = SPECIES_MAP.get(pred_idx, f"Class {pred_idx}")
            confidence = f"{np.max(probs) * 100:.1f}%"
            return {
                "Algorithm": algo_name,
                "Predicted Class": int(pred_idx),
                "Predicted Species": species_name,
                "Confidence": confidence
            }

        if selected_algo == "All Algorithms (Compare)":
            results = [
                get_prediction_row("Decision Tree"),
                get_prediction_row("Logistic Regression"),
                get_prediction_row("K-Nearest Neighbors (KNN)")
            ]
            st.table(pd.DataFrame(results))
        else:
            res = get_prediction_row(selected_algo)
            st.success(
                f"**{res['Algorithm']}** predicts: **{res['Predicted Species']}** "
                f"(Class `{res['Predicted Class']}`) with **{res['Confidence']}** confidence."
            )

    st.markdown("---")
    st.subheader("📂 Batch Prediction (Upload Unlabeled Data)")
    st.markdown("Upload a CSV file containing only the 4 measurement columns to download predictions for all rows.")
    batch_file = st.file_uploader("Upload CSV for Batch Prediction", type=["csv"], key="batch_uploader")

    if batch_file is not None:
        try:
            batch_df = pd.read_csv(batch_file)
            missing_feat = [c for c in FEATURE_COLS if c not in batch_df.columns]
            if missing_feat:
                st.error(f"Batch file is missing feature columns: `{missing_feat}`")
            else:
                batch_X = batch_df[FEATURE_COLS]
                batch_X_scaled = scaler.transform(batch_X)

                out_df = batch_df.copy()
                out_df["DT_Prediction"] = pd.Series(dt_model.predict(batch_X)).map(SPECIES_MAP)
                out_df["LR_Prediction"] = pd.Series(lr_model.predict(batch_X_scaled)).map(SPECIES_MAP)
                out_df["KNN_Prediction"] = pd.Series(knn_model.predict(batch_X_scaled)).map(SPECIES_MAP)

                st.dataframe(out_df.head(20), use_container_width=True)
                csv_data = out_df.to_csv(index=False).encode("utf-8")
                st.download_button(
                    label="⬇️ Download Predictions CSV",
                    data=csv_data,
                    file_name="iris_predictions.csv",
                    mime="text/csv"
                )
        except Exception as e:
            st.error(f"Failed to process batch file: {e}")
