# 🏠 House Price Prediction System Using Machine Learning

> **Case Study No. 183 (Capstone Project)** · B.Tech CSE 2025–29 (Semester III)  
> **Course:** Machine Learning Fundamentals (Supervised Learning – Regression | CO5)  
> **Institution:** ITM Skills University, Kharghar  
> **Author:** Prince Singh ([@PRINCE7021](https://github.com/PRINCE7021))

[![Live Streamlit App](https://img.shields.io/badge/Streamlit-Live%20Web%20App-FF4B4B?logo=streamlit&logoColor=white)](https://ml-major-project-ubezyxayqfl8txrftjbsbg.streamlit.app/)
[![GitHub Repo](https://img.shields.io/badge/GitHub-ML--Major--Project-181717?logo=github)](https://github.com/PRINCE7021/ML-Major-Project)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-Regression%20Pipeline-F7931E?logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)

---

## 🔗 Quick Links
- **Live Interactive Web App:** [https://ml-major-project-ubezyxayqfl8txrftjbsbg.streamlit.app/](https://ml-major-project-ubezyxayqfl8txrftjbsbg.streamlit.app/)
- **1-Page Executive PDF Report:** [Project_Report.pdf](Project_Report.pdf) ([Markdown source](Project_Report.md))
- **Full Training & EDA Notebook:** [model_training.ipynb](model_training.ipynb)
- **Complete ML Study Guide (Basic → Advanced):** [ML_Complete_Notes.md](ML_Complete_Notes.md) *(8 Modules, Formulas, Code & Top 25 Viva Q&A)*

---

## 📖 Table of Contents
1. [What Is This Project?](#-what-is-this-project)
2. [How to Use the Application](#-how-to-use-the-application)
3. [Foundational ML Concepts Explained](#-foundational-ml-concepts-explained)
4. [End-to-End Architecture & Workflow](#-end-to-end-architecture--workflow)
5. [Dataset Overview](#-dataset-overview)
6. [Data Cleaning & Preprocessing Pipeline](#-data-cleaning--preprocessing-pipeline)
7. [Regression Models Compared](#-regression-models-compared)
8. [Evaluation Metrics & Results](#-evaluation-metrics--results)
9. [Feature Importance Insights](#-feature-importance-insights)
10. [Demo Screenshots](#-demo-screenshots)
11. [Repository Structure](#-repository-structure)
12. [Local Installation & Running Step-by-Step](#-local-installation--running-step-by-step)

---

## 🎯 What Is This Project?

Buying, selling, or financing a home requires knowing its fair market value. Traditional property appraisals are manual, slow, and often subjective. This project solves that problem by building a **complete, production-ready Machine Learning system** that estimates residential property prices across **six Navi Mumbai nodes** (*Kharghar, Airoli, Vashi, Nerul, Panvel, and Belapur*) in seconds.

Given five simple property details—**Location**, **Area (Sq. Ft.)**, **Bedrooms (BHK)**, **Bathrooms**, and **Property Age (Years)**—the trained ML pipeline outputs:
- Estimated **Selling Price** in **₹ Lakhs** (and automatically in **₹ Crores** when ≥ ₹ 100 Lakhs)
- Estimated **Price per Sq. Ft.** in ₹
- Percentage comparison against the **Average Market Price** in that specific locality
- Interactive model diagnostics and top price-driving features

---

## 🖥️ How to Use the Application

### Option A: Use It Online (No Setup Required)
1. Open the live web app: **[ml-major-project-ubezyxayqfl8txrftjbsbg.streamlit.app](https://ml-major-project-ubezyxayqfl8txrftjbsbg.streamlit.app/)**
2. On the **Property Details** panel (left), choose:
   - **Location:** `Kharghar`, `Airoli`, `Vashi`, `Nerul`, `Panvel`, or `Belapur`
   - **Property Size (Sq. Ft.):** `450` to `4500`
   - **Bedrooms (BHK):** `1` to `5`
   - **Bathrooms:** `1` to `5`
   - **Property Age (Years):** `0` to `30`
3. View the real-time **Estimated Market Valuation** (right) and the **Valuation Comparison** bar chart.
4. Expand **📊 Model Comparison & Top Feature Drivers** at the bottom to inspect the benchmark metrics and feature importance chart.

> **Tip (Shareable Scenario Links):** `app.py` also supports URL query parameters (`location`, `area`, `bedrooms`, `bathrooms`, `age`, `expand_metrics`), e.g.:  
> `?location=Vashi&area=2450&bedrooms=4&bathrooms=4&age=2`

### Option B: Run Locally on Your Machine
See [Local Installation & Running Step-by-Step](#-local-installation--running-step-by-step) below.

---

## 🧠 Foundational ML Concepts Explained

If you are new to Machine Learning, here is every core concept required to understand how this project works from the ground up:

### 1. What Is Supervised Learning?
In **Supervised Learning**, a computer learns patterns from historical examples where **both the inputs and the correct answers are already known**.
- **Features ($X$):** The input attributes we know about a property (`Area_SqFt`, `Bedrooms`, `Bathrooms`, `Location`, `Property_Age_Years`).
- **Target ($y$):** The value we want to predict (`Selling_Price_Lakhs`).

### 2. Regression vs. Classification
Supervised learning has two main branches:
- **Classification** predicts a *category/label* (e.g., *"Spam"* vs. *"Not Spam"*).
- **Regression** predicts a *continuous numerical value* (e.g., `₹ 125.50 Lakhs`).  
Because house prices can take any continuous value, this project is a **Supervised Regression** problem.

### 3. Why Split Data into Training & Testing Sets (80/20 Split)?
If you grade a student using the exact same questions they memorized in homework, you don't know if they actually understood the subject. Similarly, in ML:
- **Training Set (80% = 760 properties):** Used by the model to learn relationships between features and prices.
- **Test Set (20% = 190 properties):** Held out completely during training (`random_state=42` for reproducibility) and used *only* at the end to measure how well the model generalizes to unseen properties.
- **Overfitting** happens when a model memorizes noise in the training data and performs poorly on new data. **Underfitting** happens when a model is too simple to capture real patterns.

### 4. Why Data Leakage Matters & How `Pipeline` Prevents It
Suppose you fill missing values using the median of the *entire* dataset before splitting into train and test sets—information from the test set leaks into training, giving overly optimistic scores.  
Wrapping all preprocessing steps and the model inside a Scikit-Learn **`Pipeline`** ensures that medians, scaling statistics ($\mu, \sigma$), and category encodings are learned **strictly from the training set**, and applied identically to the test set and to live user inputs in `app.py`.

---

## ⚙️ End-to-End Architecture & Workflow

```text
generate_dataset.py ──▶ housing_data.csv (950 rows, ~2% missing values)
                              │
                              ▼
model_training.ipynb (80/20 Split, ColumnTransformer + Pipeline)
   ├── SimpleImputer (median / most_frequent)
   ├── StandardScaler (numeric) + OneHotEncoder (Location)
   └── Train & Compare: LinearRegression vs DecisionTree vs RandomForest
                              │
                              ▼
house_price_model.pkl (Best Pipeline serialized via joblib)
                              │
                              ▼
app.py (Streamlit Web App + Deterministic Fallback Pipeline)
                              │
                              ▼
Streamlit Community Cloud (Live Interactive Web App)
```

---

## 📊 Dataset Overview

The dataset ([housing_data.csv](housing_data.csv)) is generated deterministically (`seed=42`) by [generate_dataset.py](generate_dataset.py) with **950 residential property records**:

| Column | Type | Range / Categories | Role | Description |
| :--- | :--- | :--- | :--- | :--- |
| `Area_SqFt` | `int` | `450` – `4500` | Feature | Built-up carpet/super area in square feet |
| `Bedrooms` | `int` | `1` – `5` | Feature | Number of bedrooms (BHK) |
| `Bathrooms` | `float` | `1` – `5` (~2% missing) | Feature | Number of bathrooms (19 intentional `NaN`s) |
| `Location` | `str` | `Kharghar`, `Airoli`, `Vashi`, `Nerul`, `Panvel`, `Belapur` | Feature | Navi Mumbai node (carries distinct per-sq.-ft. market rates) |
| `Property_Age_Years` | `float` | `0` – `30` (~2% missing) | Feature | Age of building in years (19 intentional `NaN`s) |
| `Selling_Price_Lakhs` | `float` | Target (₹ Lakhs) | **Target** | Simulated market price factoring area, location rate, rooms, age depreciation, and controlled noise |

> **Why ~2% intentional missing values?** Real-world real estate datasets always have incomplete entries. Introducing 19 missing values each in `Bathrooms` and `Property_Age_Years` demonstrates proper data cleaning with `SimpleImputer` instead of dropping valuable rows.

---

## 🧹 Data Cleaning & Preprocessing Pipeline

Machine learning algorithms require clean, numeric inputs with no `NaN` values. Inside [model_training.ipynb](model_training.ipynb), a Scikit-Learn `ColumnTransformer` processes numeric and categorical columns separately:

1. **Missing Value Imputation (`SimpleImputer`):**
   - **Numeric features** (`Area_SqFt`, `Bedrooms`, `Bathrooms`, `Property_Age_Years`): Filled with the **median** (`strategy="median"`), which is robust against extreme property sizes or outliers.
   - **Categorical feature** (`Location`): Filled with the **most frequent category** (`strategy="most_frequent"`).

2. **Feature Scaling (`StandardScaler`):**
   - `Area_SqFt` ranges up to `4500`, while `Bedrooms` ranges from `1` to `5`. `StandardScaler` transforms every numeric feature to have mean $0$ and standard deviation $1$:
     $$z = \frac{x - \mu}{\sigma}$$
   - This prevents large-magnitude features like `Area_SqFt` from dominating gradient/coefficient calculations in Linear Regression.

3. **Categorical Encoding (`OneHotEncoder(handle_unknown="ignore")`):**
   - Converts `Location` (text) into 6 binary indicator columns (`Location_Airoli`, `Location_Belapur`, ..., `Location_Vashi`), avoiding any false ordinal assumption (e.g., falsely implying `Vashi > Panvel` numerically as `5 > 4`).
   - `handle_unknown="ignore"` ensures the production app never crashes if an unseen location string is encountered.

---

## 🤖 Regression Models Compared

We trained and compared three regression algorithms on the exact same preprocessed 80/20 split:

### 1. Linear Regression (`LinearRegression`)
- **How it works:** Fits a straight hyperplane $\hat{y} = w_0 + w_1 x_1 + \dots + w_n x_n$ that minimizes the sum of squared errors.
- **Limitation here:** Because it only adds independent weights for `Area_SqFt` and `Location`, it cannot naturally capture **interaction effects** (e.g., an extra 1,000 sq. ft. adds far more ₹ Lakhs in **Vashi** at ₹ 13,500/sq.ft. than in **Panvel** at ₹ 7,200/sq.ft.).

### 2. Decision Tree Regressor (`DecisionTreeRegressor(random_state=42)`)
- **How it works:** Splits data recursively using simple `if-else` rules (e.g., *Is `Area_SqFt > 1850`? → Is `Location_Vashi == 1`?*) and predicts the average target price inside each leaf node.
- **Limitation here:** A single unrestricted tree captures non-linear interactions well, but easily **overfits** to specific training points, creating jagged step-function predictions and higher test variance.

### 3. Random Forest Regressor (`RandomForestRegressor(n_estimators=100, random_state=42)`) — **Selected Model**
- **How it works:** An **Ensemble Learning** method based on **Bagging (Bootstrap Aggregating)**. It trains **100 independent Decision Trees**, each on a random bootstrap sample of the data with random feature subsets at each split, and **averages their predictions**:
  $$\hat{y}_{\text{RF}} = \frac{1}{100} \sum_{t=1}^{100} \hat{y}_t$$
- **Why it wins:** Averaging 100 decorrelated trees cancels out individual tree overfitting, smoothly captures `Area × Location` non-linearities, and achieves the best accuracy and stability on unseen test properties.

---

## 📈 Evaluation Metrics & Results

### How We Measure Regression Accuracy
- **$R^2$ Score (Coefficient of Determination):** Measures the proportion of variance in house prices explained by the model ($1.0$ is perfect; $0.0$ is no better than predicting the mean).
- **MAE (Mean Absolute Error):** Average absolute difference between predicted and actual prices in ₹ Lakhs — easy to interpret directly in currency:
  $$\text{MAE} = \frac{1}{n} \sum_{i=1}^{n} |y_i - \hat{y}_i|$$
- **RMSE (Root Mean Squared Error):** Square root of average squared errors — penalizes large prediction misses more heavily than MAE:
  $$\text{RMSE} = \sqrt{\frac{1}{n} \sum_{i=1}^{n} (y_i - \hat{y}_i)^2}$$

### Observed Benchmark Comparison (Test Set: 190 Properties)

| Model | $R^2$ Score | MAE (₹ Lakhs) | RMSE (₹ Lakhs) | Verdict |
| :--- | :---: | :---: | :---: | :--- |
| **Random Forest Regressor (`n_estimators=100`)** | **0.9961** | **7.36** | **9.18** | ✅ **Selected for Deployment** |
| Decision Tree Regressor | 0.9917 | 10.75 | 13.43 | Strong non-linear fit, higher variance |
| Linear Regression | 0.9700 | 19.55 | 25.48 | Misses location × area interaction |

---

## 🔍 Feature Importance Insights

Tree-based ensembles compute **Feature Importance** by measuring how much each feature reduces prediction error (impurity/MSE) across all 100 trees:
1. **`Area_SqFt`** is overwhelmingly the #1 driver of total property price.
2. **`Location`** premiums (especially **Vashi**, **Nerul**, and **Panvel** vs. mid-tier nodes) form the second strongest group of predictors.
3. **`Property_Age_Years`** captures market depreciation over time.
4. **`Bedrooms` & `Bathrooms`** provide fine-grained room-configuration adjustments.

> **Production Note (`joblib` & Cross-Version Resilience):**  
> The full pipeline is saved to [house_price_model.pkl](house_price_model.pkl) using `joblib.dump()`. Because cloud environments (e.g., Python 3.14 + `scikit-learn 1.9.x` on Streamlit Community Cloud) may differ from local training versions (`scikit-learn 1.6.x`), [app.py](app.py) loads `house_price_model.pkl` first and automatically falls back to rebuilding the exact deterministic `RandomForestRegressor(n_estimators=100, random_state=42)` pipeline from `housing_data.csv` if a pickle version mismatch occurs.

---

## 🖼️ Demo Screenshots

### 1. Kharghar 2 BHK Valuation
![Kharghar 2 BHK Prediction](screenshots/demo_1_kharghar_2bhk.png)

### 2. Vashi 4 BHK Luxury Valuation (₹ Lakhs + ₹ Crores)
![Vashi 4 BHK Prediction](screenshots/demo_2_vashi_4bhk.png)

### 3. Model Comparison Table & Top Feature Drivers
![Model Comparison](screenshots/demo_3_model_comparison.png)

---

## 📁 Repository Structure

```text
ML-Major-Project/
├── app.py                   # Interactive Streamlit web application (with fallback pipeline)
├── generate_dataset.py      # Reproducible synthetic housing dataset generator (950 records)
├── housing_data.csv         # Generated dataset (~2% intentional missing values)
├── model_training.ipynb     # Executed Jupyter Notebook (EDA, Preprocessing, Training, Plots)
├── house_price_model.pkl    # Serialized Scikit-Learn Pipeline (Preprocessor + Random Forest)
├── requirements.txt         # Clean Streamlit Community Cloud runtime dependencies
├── Project_Report.md        # 1-page executive report source (Markdown)
├── Project_Report.pdf       # Formatted 1-page executive report (PDF)
├── ML_Complete_Notes.md     # Complete ML study guide (Basic to Advanced + 25 Viva Q&A)
├── screenshots/             # Automated high-resolution Streamlit UI screenshots
├── .gitignore               # Python/macOS ignores (keeps model, dataset, PDF, screenshots)
└── README.md                # Full project & ML concepts documentation
```

---

## 🚀 Local Installation & Running Step-by-Step

### 1. Clone the Repository
```bash
git clone https://github.com/PRINCE7021/ML-Major-Project.git
cd ML-Major-Project
```

### 2. Create a Virtual Environment & Install Dependencies
```bash
python3 -m venv .venv
source .venv/bin/activate        # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 3. (Optional) Regenerate Dataset or Re-run Training Notebook
```bash
python3 generate_dataset.py
jupyter notebook model_training.ipynb
```

### 4. Launch the Streamlit Web Application
```bash
streamlit run app.py
```
Your browser will open automatically at `http://localhost:8501`.

---

## 📜 Academic Credits
- **Case Study:** Case Study No. 183 — *House Price Prediction System Using Machine Learning*
- **Program:** B.Tech CSE 2025–29, Semester III — *Machine Learning Fundamentals (CO5)*
- **Institution:** ITM Skills University, Kharghar
- **Author:** **Prince Singh** · [GitHub (@PRINCE7021)](https://github.com/PRINCE7021)
