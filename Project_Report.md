# House Price Prediction System Using Machine Learning
**Case Study No. 183** | **B.Tech CSE 2025–29, Semester III — Machine Learning Fundamentals (CO5)**  
**Author:** Prince Singh (`PRINCE7021`) | **Institution:** ITM Skills University, Kharghar

## 1. Problem Statement
Accurate residential property valuation is critical for real estate agencies, buyers, and lenders. Manual appraisals are slow and subjective. This project builds an end-to-end supervised regression system that predicts residential property selling prices (in ₹ Lakhs) from structural and locational attributes, deployed as an interactive Streamlit web application.

## 2. Dataset & Preprocessing
A synthetic urban residential dataset (`housing_data.csv`, **950 records**) was generated for six Navi Mumbai nodes (`Kharghar`, `Airoli`, `Vashi`, `Nerul`, `Panvel`, `Belapur`) with features: `Area_SqFt` (450–4500), `Bedrooms` (1–5), `Bathrooms` (1–5), `Location`, `Property_Age_Years` (0–30), and target `Selling_Price_Lakhs`. To mirror real-world data imperfections, ~2% missing values were introduced in `Bathrooms` and `Property_Age_Years`.

Using an 80/20 train-test split (`random_state=42`), a Scikit-Learn `ColumnTransformer` + `Pipeline` was constructed:
- **Numerical features:** `SimpleImputer(strategy="median")` followed by `StandardScaler`.
- **Categorical feature (`Location`):** `SimpleImputer(strategy="most_frequent")` followed by `OneHotEncoder(handle_unknown="ignore")`.

## 3. Model Comparison & Selection
Three regression algorithms were trained and evaluated on the held-out test set:

| Model | $R^2$ Score | MAE (₹ Lakhs) | RMSE (₹ Lakhs) |
| :--- | :---: | :---: | :---: |
| **Random Forest Regressor (`n_estimators=100`)** | **0.9961** | **7.36** | **9.18** |
| Decision Tree Regressor | 0.9917 | 10.75 | 13.43 |
| Linear Regression | 0.9700 | 19.55 | 25.48 |

**Justification:** The **Random Forest Regressor** was selected as the production model because it achieved the highest $R^2$ (0.9961) and lowest error (MAE 7.36 L, RMSE 9.18 L). Unlike Linear Regression, it captures non-linear interactions between location premiums and property size; unlike a single Decision Tree, bagging 100 trees prevents overfitting and reduces variance.

## 4. Key Feature Insights & Deployment
Feature importance analysis from the Random Forest model confirmed that **`Area_SqFt`** is the dominant price driver, followed by **`Location`** premiums (with Vashi and Nerul commanding the highest rates), **`Property_Age_Years`** (depreciation), and room counts (`Bedrooms`, `Bathrooms`).

The complete preprocessing and Random Forest pipeline was serialized via `joblib` (`house_price_model.pkl`) and integrated into `app.py` using Streamlit. The app provides real-time price predictions (₹ Lakhs / ₹ Crores), rate per sq. ft., a comparison chart against the selected location's market average, and model diagnostics, ready for one-click deployment on Streamlit Community Cloud.
