# House Price Prediction System Using Machine Learning
**Case Study No. 183** | **B.Tech CSE 2025–29, Semester III — Machine Learning Fundamentals (CO5)**  
**Author:** Prince Singh (`PRINCE7021`) | **Institution:** ITM Skills University, Kharghar  
**GitHub Repository:** [https://github.com/PRINCE7021/ML-Major-Project](https://github.com/PRINCE7021/ML-Major-Project)  
**Live Streamlit App:** [https://ml-major-project-ubezyxayqfl8txrftjbsbg.streamlit.app/](https://ml-major-project-ubezyxayqfl8txrftjbsbg.streamlit.app/)

## 1. Problem Statement
Accurate residential property valuation is essential for real estate agencies, buyers, and lenders, yet manual appraisals are slow and subjective. This project implements an end-to-end supervised regression system that predicts residential property selling prices (in ₹ Lakhs) from structural and locational attributes, deployed as an interactive Streamlit web application.

## 2. Dataset & Preprocessing
A synthetic urban residential dataset (`housing_data.csv`, **950 records**) was generated for six Navi Mumbai nodes (`Kharghar`, `Airoli`, `Vashi`, `Nerul`, `Panvel`, `Belapur`) with features: `Area_SqFt` (450–4500), `Bedrooms` (1–5), `Bathrooms` (1–5), `Location`, `Property_Age_Years` (0–30), and target `Selling_Price_Lakhs`. To mirror real-world data imperfections, ~2% missing values (19 records each) were introduced in `Bathrooms` and `Property_Age_Years`.

Using an 80/20 train-test split (`random_state=42`), a Scikit-Learn `ColumnTransformer` + `Pipeline` was built:
- **Numerical features:** `SimpleImputer(strategy="median")` followed by `StandardScaler`.
- **Categorical feature (`Location`):** `SimpleImputer(strategy="most_frequent")` followed by `OneHotEncoder(handle_unknown="ignore")`.

## 3. Model Comparison & Justification
Three regression algorithms were trained and evaluated on the 190 held-out test records:

| Model | $R^2$ Score | MAE (₹ Lakhs) | RMSE (₹ Lakhs) |
| :--- | :---: | :---: | :---: |
| **Random Forest Regressor (`n_estimators=100`)** | **0.9961** | **7.36** | **9.18** |
| Decision Tree Regressor | 0.9917 | 10.75 | 13.43 |
| Linear Regression | 0.9700 | 19.55 | 25.48 |

**Selection Rationale:** **Random Forest Regressor** achieved the highest $R^2$ (`0.9961`) and lowest error (`MAE = 7.36 L`, `RMSE = 9.18 L`). Unlike Linear Regression, it captures non-linear interactions between location premiums and area; unlike a single Decision Tree, bagging 100 trees prevents overfitting and reduces variance.

## 4. Feature Insights & Deployment Workflow
Feature importance analysis confirmed that **`Area_SqFt`** is the primary price driver, followed by **`Location`** premiums (led by Vashi and Nerul), **`Property_Age_Years`** depreciation, and room counts (`Bedrooms`, `Bathrooms`).

The preprocessing and Random Forest pipeline was serialized via `joblib` (`house_price_model.pkl`) and served in `app.py` with an automatic deterministic fallback pipeline for cross-version `scikit-learn` compatibility. Deployed on **Streamlit Community Cloud** directly from GitHub (`PRINCE7021/ML-Major-Project`), the live app delivers instant valuations (₹ Lakhs / ₹ Crores), rate per sq. ft., location market comparisons, and model diagnostics.
