import streamlit as st
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier

st.set_page_config(page_title="Iris Flower Prediction", page_icon="🌸")

# ---------- Load data and train model (cached so it runs once) ----------
@st.cache_resource
def load_model():
    iris = load_iris(as_frame=True)
    X, y = iris.data, iris.target
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X, y)
    return model, iris.target_names, X

model, class_names, X = load_model()

# ---------- Title ----------
st.title("🌸 Iris Flower Prediction")
st.write("Enter flower measurements to predict the Iris flower species.")
st.divider()

# ---------- Inputs ----------
st.header("Enter Flower Measurements")

col1, col2 = st.columns(2)

with col1:
    sepal_length = st.slider(
        "Sepal Length (cm)",
        float(X["sepal length (cm)"].min()),
        float(X["sepal length (cm)"].max()),
        float(X["sepal length (cm)"].mean()),
        step=0.01,
    )
    sepal_width = st.slider(
        "Sepal Width (cm)",
        float(X["sepal width (cm)"].min()),
        float(X["sepal width (cm)"].max()),
        float(X["sepal width (cm)"].mean()),
        step=0.01,
    )

with col2:
    petal_length = st.slider(
        "Petal Length (cm)",
        float(X["petal length (cm)"].min()),
        float(X["petal length (cm)"].max()),
        float(X["petal length (cm)"].mean()),
        step=0.01,
    )
    petal_width = st.slider(
        "Petal Width (cm)",
        float(X["petal width (cm)"].min()),
        float(X["petal width (cm)"].max()),
        float(X["petal width (cm)"].mean()),
        step=0.01,
    )

st.divider()

# ---------- Prediction ----------
if st.button("Predict Flower", type="primary"):
    input_df = pd.DataFrame(
        [[sepal_length, sepal_width, petal_length, petal_width]],
        columns=X.columns,
    )

    prediction = model.predict(input_df)[0]
    probabilities = model.predict_proba(input_df)[0]

    st.success(f"Predicted Flower: {class_names[prediction].capitalize()}")

    st.header("Prediction Probabilities")
    prob_df = pd.DataFrame(
        {"Species": class_names, "Probability": probabilities}
    )
    st.bar_chart(prob_df, x="Species", y="Probability")

    st.caption("Probabilities are model estimates, not guaranteed real-world accuracy.")

st.divider()
st.caption("Developed using Python, Scikit-learn and Streamlit")