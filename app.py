import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# ======================================
# PAGE CONFIG
# ======================================

st.set_page_config(
    page_title="Iris Classification",
    page_icon="🌸",
    layout="wide"
)

# ======================================
# LOAD CSS
# ======================================

def load_css(file_name):
    with open(file_name) as f:
        st.markdown(
            f"<style>{f.read()}</style>",
            unsafe_allow_html=True
        )

load_css("style.css")

# ======================================
# LOAD DATA
# ======================================

df = pd.read_csv("data/iris.csv")

# ======================================
# HEADER
# ======================================

st.markdown("""
<div class="main-header">

<h1>🌸 Iris Classification using KNN</h1>

<p>
Machine Learning Classification Dashboard
</p>

</div>
""", unsafe_allow_html=True)

# ======================================
# SIDEBAR
# ======================================

st.sidebar.title("🤖 Iris Prediction")
st.sidebar.markdown("### Enter Iris Features")

# ======================================
# USER HYPERPARAMETERS
# ======================================

st.sidebar.markdown("---")
st.sidebar.subheader("⚙️ Select KNN Hyperparameters")

n_neighbors = st.sidebar.slider(
    "Number of Neighbors (K)",
    1,
    15,
    5
)

weights = st.sidebar.selectbox(
    "Weights",
    ["uniform", "distance"]
)

metric = st.sidebar.selectbox(
    "Distance Metric",
    ["minkowski", "euclidean", "manhattan"]
)

algorithm = st.sidebar.selectbox(
    "Algorithm",
    ["auto", "ball_tree", "kd_tree", "brute"]
)

# ======================================
# TRAIN MODEL
# ======================================

from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

X = df[
    [
        "sepal length (cm)",
        "sepal width (cm)",
        "petal length (cm)",
        "petal width (cm)"
    ]
]

y = df["target"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

model = KNeighborsClassifier(
    n_neighbors=n_neighbors,
    weights=weights,
    metric=metric,
    algorithm=algorithm
)

model.fit(X_train, y_train)

# ======================================
# FEATURE INPUTS
# ======================================

st.sidebar.markdown("---")

sepal_length = st.sidebar.slider(
    "Sepal Length",
    float(df["sepal length (cm)"].min()),
    float(df["sepal length (cm)"].max()),
    5.0
)

sepal_width = st.sidebar.slider(
    "Sepal Width",
    float(df["sepal width (cm)"].min()),
    float(df["sepal width (cm)"].max()),
    3.0
)

petal_length = st.sidebar.slider(
    "Petal Length",
    float(df["petal length (cm)"].min()),
    float(df["petal length (cm)"].max()),
    4.0
)

petal_width = st.sidebar.slider(
    "Petal Width",
    float(df["petal width (cm)"].min()),
    float(df["petal width (cm)"].max()),
    1.2
)

# ======================================
# PREDICTION
# ======================================

if st.sidebar.button("Predict Iris Class 🌸"):

    input_data = np.array([[
        sepal_length,
        sepal_width,
        petal_length,
        petal_width
    ]])

    input_scaled = scaler.transform(input_data)

    prediction = model.predict(input_scaled)[0]

    class_names = [
        "Setosa",
        "Versicolor",
        "Virginica"
    ]

    result = class_names[prediction]

    st.sidebar.markdown(
        f"""
        <div class="prediction-box">

        🌸 Predicted Iris Class

        <br><br>

        <h1>{result}</h1>

        </div>
        """,
        unsafe_allow_html=True
    )

# ======================================
# NAVIGATION
# ======================================

section = st.radio(
    "📌 Navigation",
    [
        "Dashboard",
        "Dataset Overview",
        "Visualizations"
    ],
    horizontal=True
)

# ======================================
# DASHBOARD
# ======================================

if section == "Dashboard":

    st.subheader("📊 Dataset Summary")

    c1, c2, c3 = st.columns(3)

    c1.metric("Rows", df.shape[0])
    c2.metric("Columns", df.shape[1])
    c3.metric("Classes", len(df["target"].unique()))

    st.subheader("🔥 Correlation Heatmap")

    fig, ax = plt.subplots(figsize=(10, 6))

    sns.heatmap(
        df.corr(),
        cmap="Blues",
        annot=True
    )

    st.pyplot(fig)

# ======================================
# DATASET OVERVIEW
# ======================================

elif section == "Dataset Overview":

    st.subheader("📋 Dataset Preview")
    st.dataframe(df.head(10))

    st.subheader("📈 Statistical Summary")
    st.dataframe(df.describe())

# ======================================
# VISUALIZATIONS
# ======================================

elif section == "Visualizations":

    st.subheader("🌸 Sepal Length Distribution")

    fig, ax = plt.subplots(figsize=(8, 5))

    sns.histplot(
        df["sepal length (cm)"],
        kde=True,
        color="skyblue"
    )

    st.pyplot(fig)

    st.subheader("🌼 Sepal Length vs Petal Length")

    fig, ax = plt.subplots(figsize=(8, 5))

    sns.scatterplot(
        x=df["sepal length (cm)"],
        y=df["petal length (cm)"],
        hue=df["target"]
    )

    st.pyplot(fig)

    st.subheader("📊 Iris Class Distribution")

    fig, ax = plt.subplots(figsize=(8, 5))

    sns.countplot(
        x=df["target"]
    )

    st.pyplot(fig)