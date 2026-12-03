"""
Interactive Streamlit Web Application
Case Study No. 183: House Price Prediction System Using Machine Learning
Author: Prince Singh (GitHub: PRINCE7021)
"""

from pathlib import Path
import warnings
import joblib
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "house_price_model.pkl"
DATA_PATH = BASE_DIR / "housing_data.csv"

LOCATIONS = ["Kharghar", "Airoli", "Vashi", "Nerul", "Panvel", "Belapur"]

st.set_page_config(
    page_title="House Price Prediction System | Case Study 183",
    page_icon="🏠",
    layout="wide",
)


def _train_fallback_pipeline() -> Pipeline:
    """Train the deterministic Random Forest pipeline if pickle versions differ."""
    raw_df = pd.read_csv(DATA_PATH)
    X = raw_df.drop(columns=["Selling_Price_Lakhs"])
    y = raw_df["Selling_Price_Lakhs"]
    X_train, _, y_train, _ = train_test_split(X, y, test_size=0.20, random_state=42)

    numeric_features = ["Area_SqFt", "Bedrooms", "Bathrooms", "Property_Age_Years"]
    categorical_features = ["Location"]

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric_features,
            ),
            (
                "cat",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                categorical_features,
            ),
        ]
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", RandomForestRegressor(n_estimators=100, random_state=42)),
        ]
    )
    pipeline.fit(X_train, y_train)
    return pipeline


@st.cache_resource
def load_model():
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            return joblib.load(MODEL_PATH)
    except Exception:
        return _train_fallback_pipeline()


@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)


def get_query_int(key: str, default: int, min_val: int, max_val: int) -> int:
    raw = st.query_params.get(key)
    if raw is None:
        return default
    try:
        val = int(raw)
        return max(min_val, min(max_val, val))
    except ValueError:
        return default


model = load_model()
df = load_data()

# Query parameter defaults for reproducible demo scenarios
default_loc = st.query_params.get("location", "Kharghar")
if default_loc not in LOCATIONS:
    default_loc = "Kharghar"
default_area = get_query_int("area", 1150, 450, 4500)
default_bedrooms = get_query_int("bedrooms", 2, 1, 5)
default_bathrooms = get_query_int("bathrooms", 2, 1, 5)
default_age = get_query_int("age", 4, 0, 30)
expand_metrics = st.query_params.get("expand_metrics", "0") == "1"

# Header
st.title("🏠 House Price Prediction System")
st.markdown(
    "**Case Study No. 183** · *Machine Learning Fundamentals (Supervised Learning – Regression | CO5)*  \n"
    "ITM Skills University, Kharghar · Built by **Prince Singh** (`PRINCE7021`)"
)
st.divider()

# Two-column layout: Inputs (left) & Results (right)
col_input, col_result = st.columns([1, 1.35], gap="large")

with col_input:
    st.subheader("Property Details")
    location = st.selectbox(
        "Location (Navi Mumbai Node)",
        options=LOCATIONS,
        index=LOCATIONS.index(default_loc),
    )
    area_sqft = st.slider(
        "Property Size (Sq. Ft.)",
        min_value=450,
        max_value=4500,
        value=default_area,
        step=25,
    )
    c1, c2 = st.columns(2)
    with c1:
        bedrooms = st.number_input(
            "Bedrooms (BHK)",
            min_value=1,
            max_value=5,
            value=default_bedrooms,
            step=1,
        )
    with c2:
        bathrooms = st.number_input(
            "Bathrooms",
            min_value=1,
            max_value=5,
            value=default_bathrooms,
            step=1,
        )
    property_age = st.slider(
        "Property Age (Years)",
        min_value=0,
        max_value=30,
        value=default_age,
        step=1,
    )

# Run prediction
input_df = pd.DataFrame(
    [
        {
            "Area_SqFt": area_sqft,
            "Bedrooms": bedrooms,
            "Bathrooms": bathrooms,
            "Location": location,
            "Property_Age_Years": property_age,
        }
    ]
)
predicted_lakhs = float(model.predict(input_df)[0])
price_per_sqft_inr = (predicted_lakhs * 100_000) / area_sqft
loc_avg_lakhs = float(df[df["Location"] == location]["Selling_Price_Lakhs"].mean())

with col_result:
    st.subheader("Estimated Market Valuation")

    m1, m2, m3 = st.columns(3)
    with m1:
        if predicted_lakhs >= 100:
            st.metric(
                label="Predicted Price",
                value=f"₹ {predicted_lakhs:.2f} L",
                delta=f"₹ {predicted_lakhs / 100:.2f} Cr",
            )
        else:
            st.metric(
                label="Predicted Price",
                value=f"₹ {predicted_lakhs:.2f} L",
            )
    with m2:
        st.metric(
            label="Est. Rate / Sq. Ft.",
            value=f"₹ {price_per_sqft_inr:,.0f}",
        )
    with m3:
        diff_pct = ((predicted_lakhs - loc_avg_lakhs) / loc_avg_lakhs) * 100
        st.metric(
            label=f"{location} Avg Price",
            value=f"₹ {loc_avg_lakhs:.2f} L",
            delta=f"{diff_pct:+.1f}% vs avg",
        )

    # Bar chart comparing Predicted Price vs Location Average
    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    labels = ["Predicted Property", f"{location} Market Avg"]
    values = [predicted_lakhs, loc_avg_lakhs]
    colors = ["#2563eb", "#64748b"]
    bars = ax.bar(labels, values, color=colors, width=0.45)
    ax.set_ylabel("Price (₹ Lakhs)")
    ax.set_title(f"Valuation Comparison — {location}", fontsize=11, fontweight="bold")
    ax.set_ylim(0, max(values) * 1.22)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    for bar, val in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + max(values) * 0.03,
            f"₹ {val:.1f} L",
            ha="center",
            va="bottom",
            fontweight="bold",
            fontsize=10,
        )
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

st.divider()

with st.expander("📊 Model Comparison & Top Feature Drivers", expanded=expand_metrics):
    exp_col1, exp_col2 = st.columns(2, gap="large")
    with exp_col1:
        st.markdown("#### Regression Model Performance (80/20 Split)")
        comparison_df = pd.DataFrame(
            [
                {"Model": "Random Forest Regressor", "R² Score": 0.9961, "MAE (Lakhs)": 7.36, "RMSE (Lakhs)": 9.18},
                {"Model": "Decision Tree Regressor", "R² Score": 0.9917, "MAE (Lakhs)": 10.75, "RMSE (Lakhs)": 13.43},
                {"Model": "Linear Regression", "R² Score": 0.9700, "MAE (Lakhs)": 19.55, "RMSE (Lakhs)": 25.48},
            ]
        )
        st.dataframe(comparison_df, width="stretch", hide_index=True)
        st.caption(
            "Random Forest Regressor (100 trees) was selected for deployment due to its highest R² score "
            "and lowest MAE/RMSE on unseen test data."
        )

    with exp_col2:
        st.markdown("#### Top Feature Drivers (Random Forest)")
        rf_model = model.named_steps["model"]
        ohe_names = (
            model.named_steps["preprocessor"]
            .named_transformers_["cat"]
            .named_steps["onehot"]
            .get_feature_names_out(["Location"])
        )
        feat_names = ["Area_SqFt", "Bedrooms", "Bathrooms", "Property_Age_Years"] + list(ohe_names)
        imp_df = (
            pd.DataFrame({"Feature": feat_names, "Importance": rf_model.feature_importances_})
            .sort_values(by="Importance", ascending=False)
            .head(6)
        )
        st.bar_chart(imp_df.set_index("Feature")["Importance"])
