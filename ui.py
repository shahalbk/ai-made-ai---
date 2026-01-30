import streamlit as st
import requests
import pandas as pd

BACKEND_URL = "http://127.0.0.1:8000"

# -------------------- PAGE CONFIG --------------------

st.set_page_config(
    page_title="AI Driven AI",
    layout="centered"
)

st.title("🤖 AI Driven AI")
st.caption("Dataset → LLM-generated model → Train → Predict")

# -------------------- SESSION STATE --------------------

if "df" not in st.session_state:
    st.session_state.df = None

if "model_ready" not in st.session_state:
    st.session_state.model_ready = False

# -------------------- 1️⃣ UPLOAD DATASET --------------------

st.header("1️⃣ Upload Dataset")

uploaded_file = st.file_uploader(
    "Upload CSV file",
    type=["csv"]
)

if uploaded_file is not None:
    try:
        df = pd.read_csv(uploaded_file)
        st.session_state.df = df

        uploaded_file.seek(0)

        files = {"file": uploaded_file}
        res = requests.post(
            f"{BACKEND_URL}/upload-data/",
            files=files,
            timeout=30
        )

        if res.ok:
            st.success("Dataset uploaded successfully")
            st.dataframe(df.head())
        else:
            st.error(res.text)

    except Exception as e:
        st.error(f"Failed to process CSV: {e}")

# -------------------- 2️⃣ GENERATE MODEL --------------------

st.header("2️⃣ Generate Model")

prompt = st.text_area(
    "Model generation prompt",
    value="Create a PyTorch regression model using a Model class",
    height=80
)

if st.button("Generate Model"):
    if st.session_state.df is None:
        st.warning("Upload a dataset first.")
    else:
        with st.spinner("Generating model with Qwen..."):
            res = requests.post(
                f"{BACKEND_URL}/generate-model/",
                json={"prompt": prompt},
                timeout=120
            )

        if res.ok:
            st.success(res.json())
            st.session_state.model_ready = True
        else:
            st.error(res.text)

# -------------------- 3️⃣ TRAIN MODEL --------------------

st.header("3️⃣ Train Model")

epochs = st.slider(
    "Epochs",
    min_value=100,
    max_value=1000,
    value=500,
    step=50
)

lr = st.select_slider(
    "Learning Rate",
    options=[0.1, 0.01, 0.001],
    value=0.01
)

if st.button("Train"):
    if not st.session_state.model_ready:
        st.warning("Generate a model first.")
    else:
        with st.spinner("Training model..."):
            res = requests.post(
                f"{BACKEND_URL}/train-model/",
                json={
                    "epochs": epochs,
                    "lr": lr
                },
                timeout=300
            )

        if res.ok:
            st.success(res.json())
        else:
            st.error(res.text)

# -------------------- 4️⃣ PREDICT --------------------

st.header("4️⃣ Predict")

if st.session_state.df is not None:
    feature_columns = st.session_state.df.columns[:-1]

    st.write("Enter input values:")

    inputs = []
    for col in feature_columns:
        value = st.number_input(
            f"{col}",
            value=0.0,
            format="%.4f"
        )
        inputs.append(value)

    if st.button("Predict"):
        with st.spinner("Running inference..."):
            res = requests.post(
                f"{BACKEND_URL}/run-model/",
                json={"inputs": inputs},
                timeout=30
            )

        if res.ok:
            st.success(res.json())
        else:
            st.error(res.text)
else:
    st.info("Upload a dataset to enable prediction inputs.")