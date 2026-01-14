import os
import pandas as pd
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import joblib


DATA_FEAT = os.path.join("data", "raw", "features.csv")
DATA_TARG = os.path.join("data", "raw", "target.csv")
MODEL_PATH = os.path.join("models", "quick_model.pkl")


def load_csv(path):
    try:
        return pd.read_csv(path)
    except Exception as e:
        st.error(f"Could not read {path}: {e}")
        return None


def main():
    st.title("Quick Streamlit Test Interface")

    st.markdown("Simple UI to inspect `data/raw` and train a small test model.")

    df = None
    y = None
    if os.path.exists(DATA_FEAT):
        df = load_csv(DATA_FEAT)
    if os.path.exists(DATA_TARG):
        ydf = load_csv(DATA_TARG)
        # target may be a single-column CSV or a Series saved as CSV
        if ydf is not None:
            if ydf.shape[1] == 1:
                y = ydf.iloc[:, 0]
            else:
                # try common column names
                for col in ("target", "y", "label"):
                    if col in ydf.columns:
                        y = ydf[col]
                        break

    if df is None:
        st.warning("No `data/raw/features.csv` found. You can upload CSV below.")
        uploaded = st.file_uploader("Upload features CSV", type=["csv"])
        if uploaded is not None:
            df = pd.read_csv(uploaded)
    else:
        st.success(f"Loaded features from `{DATA_FEAT}` — shape: {df.shape}")

    if y is None:
        st.info("No `data/raw/target.csv` found or could not infer target.")
    else:
        st.success(f"Loaded target from `{DATA_TARG}` — length: {len(y)}")

    if df is not None:
        st.subheader("Data preview")
        st.dataframe(df.head())
        st.subheader("Basic stats")
        st.write(df.describe())

    st.sidebar.header("Quick train options")
    test_size = st.sidebar.slider("Test set fraction", 0.1, 0.5, 0.2)
    random_state = st.sidebar.number_input("Random seed", value=42)

    if st.sidebar.button("Train quick LogisticRegression"):
        if df is None or y is None:
            st.error("Both features and target are required to train.")
        else:
            X = df.copy()
            # try to convert non-numeric columns
            X = X.apply(pd.to_numeric, errors="coerce").fillna(0)
            try:
                X_train, X_test, y_train, y_test = train_test_split(
                    X, y, test_size=test_size, random_state=random_state
                )
                clf = LogisticRegression(max_iter=1000)
                clf.fit(X_train, y_train)
                preds = clf.predict(X_test)
                acc = accuracy_score(y_test, preds)
                st.success(f"Trained quick model — accuracy: {acc:.4f}")
                os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
                joblib.dump(clf, MODEL_PATH)
                st.info(f"Saved model to `{MODEL_PATH}`")
            except Exception as e:
                st.error(f"Training failed: {e}")

    st.subheader("Prediction (saved model)")
    if os.path.exists(MODEL_PATH):
        try:
            model = joblib.load(MODEL_PATH)
            st.write("Loaded model:", MODEL_PATH)
            if df is not None and st.button("Predict first row" ):
                X = df.copy()
                X = X.apply(pd.to_numeric, errors="coerce").fillna(0)
                sample = X.iloc[[0]]
                pred = model.predict(sample)[0]
                probs = None
                if hasattr(model, "predict_proba"):
                    probs = model.predict_proba(sample)[0].tolist()
                st.write({"prediction": int(pred), "proba": probs})
        except Exception as e:
            st.error(f"Could not load model: {e}")
    else:
        st.info(f"No saved quick model at `{MODEL_PATH}`. Train one from the sidebar.")


if __name__ == "__main__":
    main()
