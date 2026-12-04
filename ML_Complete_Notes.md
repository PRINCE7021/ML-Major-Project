# Complete Machine Learning Study Guide (Basic to Advanced)

> **Author:** Prince Singh ([@PRINCE7021](https://github.com/PRINCE7021))  
> **Program:** B.Tech CSE (2025–29) · **Course:** Machine Learning Fundamentals  
> **Institution:** ITM Skills University, Kharghar  
> **Purpose:** Comprehensive exam, practical viva, and technical interview reference covering Supervised, Unsupervised, Ensemble, and Production Machine Learning with `scikit-learn`.

---

## Table of Contents

- [Module 1: Introduction to Machine Learning](#module-1-introduction-to-machine-learning)
  - [1.1 What Is Machine Learning?](#11-what-is-machine-learning)
  - [1.2 Traditional Programming vs. Machine Learning](#12-traditional-programming-vs-machine-learning)
  - [1.3 Types of Machine Learning](#13-types-of-machine-learning)
  - [1.4 End-to-End ML Lifecycle](#14-end-to-end-ml-lifecycle)
- [Module 2: Data Preprocessing and Feature Engineering](#module-2-data-preprocessing-and-feature-engineering)
  - [2.1 Handling Missing Values](#21-handling-missing-values)
  - [2.2 Feature Encoding and Dummy Variable Trap](#22-feature-encoding-and-dummy-variable-trap)
  - [2.3 Feature Scaling: StandardScaler vs. MinMaxScaler](#23-feature-scaling-standardscaler-vs-minmaxscaler)
  - [2.4 Outlier Detection: IQR and Z-Score](#24-outlier-detection-iqr-and-z-score)
  - [2.5 Train-Test Split and Data Leakage Prevention](#25-train-test-split-and-data-leakage-prevention)
- [Module 3: Supervised Learning — Regression](#module-3-supervised-learning--regression)
  - [3.1 Simple and Multiple Linear Regression](#31-simple-and-multiple-linear-regression)
  - [3.2 Polynomial Regression and Regularization (Ridge, Lasso, ElasticNet)](#32-polynomial-regression-and-regularization-ridge-lasso-elasticnet)
  - [3.3 Tree-Based Regressors (Decision Tree and Random Forest)](#33-tree-based-regressors-decision-tree-and-random-forest)
  - [3.4 Regression Evaluation Metrics](#34-regression-evaluation-metrics)
- [Module 4: Supervised Learning — Classification](#module-4-supervised-learning--classification)
  - [4.1 Logistic Regression](#41-logistic-regression)
  - [4.2 K-Nearest Neighbors (KNN)](#42-k-nearest-neighbors-knn)
  - [4.3 Support Vector Machines (SVM)](#43-support-vector-machines-svm)
  - [4.4 Naive Bayes](#44-naive-bayes)
  - [4.5 Classification Evaluation Metrics and ROC-AUC](#45-classification-evaluation-metrics-and-roc-auc)
- [Module 5: Ensemble Learning and Boosting](#module-5-ensemble-learning-and-boosting)
  - [5.1 Bagging vs. Boosting Intuition](#51-bagging-vs-boosting-intuition)
  - [5.2 Random Forest](#52-random-forest)
  - [5.3 Gradient Boosting, XGBoost, LightGBM, and CatBoost](#53-gradient-boosting-xgboost-lightgbm-and-catboost)
- [Module 6: Unsupervised Learning](#module-6-unsupervised-learning)
  - [6.1 Clustering: K-Means, Hierarchical, and DBSCAN](#61-clustering-k-means-hierarchical-and-dbscan)
  - [6.2 Dimensionality Reduction: PCA and t-SNE](#62-dimensionality-reduction-pca-and-t-sne)
- [Module 7: Model Optimization and Advanced Concepts](#module-7-model-optimization-and-advanced-concepts)
  - [7.1 Bias-Variance Tradeoff (Underfitting vs. Overfitting)](#71-bias-variance-tradeoff-underfitting-vs-overfitting)
  - [7.2 Cross-Validation (K-Fold and Stratified K-Fold)](#72-cross-validation-k-fold-and-stratified-k-fold)
  - [7.3 Hyperparameter Tuning (GridSearchCV vs. RandomizedSearchCV)](#73-hyperparameter-tuning-gridsearchcv-vs-randomizedsearchcv)
  - [7.4 Handling Imbalanced Datasets](#74-handling-imbalanced-datasets)
  - [7.5 Model Serialization and Deployment Basics](#75-model-serialization-and-deployment-basics)
- [Module 8: Quick Cheat Sheet and Top 25 Viva / Interview Q&A](#module-8-quick-cheat-sheet-and-top-25-viva--interview-qa)
  - [8.1 Master Algorithm Comparison Table](#81-master-algorithm-comparison-table)
  - [8.2 Top 25 ML Viva and Interview Questions](#82-top-25-ml-viva-and-interview-questions)

---

## Module 1: Introduction to Machine Learning

### 1.1 What Is Machine Learning?
**Machine Learning (ML)** is a subfield of Artificial Intelligence where algorithms learn mathematical patterns directly from historical data to make predictions or decisions on unseen data without being explicitly programmed with hard-coded rules.

> **Tom Mitchell's Classic Definition:**  
> *"A computer program is said to learn from experience $E$ with respect to some class of tasks $T$ and performance measure $P$, if its performance at tasks in $T$, as measured by $P$, improves with experience $E$."*

- **Task ($T$):** Predicting house prices in ₹ Lakhs.
- **Experience ($E$):** Historical dataset of 950 houses with area, rooms, age, location, and selling price.
- **Performance ($P$):** $R^2$ Score, MAE, or RMSE on unseen test houses.

---

### 1.2 Traditional Programming vs. Machine Learning

```text
Traditional Programming:
  [ Data ] + [ Explicit Rules (if/else) ] ──▶ [ Program ] ──▶ [ Output ]

Machine Learning:
  [ Data ] + [ Historical Outputs (Labels) ] ──▶ [ ML Algorithm ] ──▶ [ Learned Model (Rules) ]
  [ New Data ] + [ Learned Model ] ─────────────────────────────────▶ [ Prediction ]
```

| Dimension | Traditional Programming | Machine Learning |
| :--- | :--- | :--- |
| **Logic Creation** | Human writes explicit `if-else` rules | Algorithm learns weights/rules from data |
| **Best For** | Deterministic rules (tax math, sorting) | Complex patterns (vision, spam, house pricing) |
| **Adaptability** | Requires manual code updates | Retrain on new data to adapt |
| **Interpretability** | 100% transparent | Ranges from transparent (Linear) to black-box (Ensembles/NNs) |

---

### 1.3 Types of Machine Learning

| Paradigm | Training Data | Goal | Real-World Examples |
| :--- | :--- | :--- | :--- |
| **Supervised Learning** | Labeled $(X, y)$ pairs | Predict continuous value (**Regression**) or category (**Classification**) | House price prediction, spam detection, loan default risk |
| **Unsupervised Learning** | Unlabeled $(X)$ only | Discover hidden structure (**Clustering**, **Dimensionality Reduction**) | Customer segmentation, anomaly detection, PCA compression |
| **Semi-Supervised Learning** | Small labeled + large unlabeled set | Leverage unlabeled data to improve generalization | Medical imaging (few doctor labels, thousands of scans) |
| **Reinforcement Learning** | Agent, Environment, Actions, Rewards | Learn optimal policy $\pi(s)$ maximizing cumulative reward | Game playing (AlphaGo), robotics control, dynamic pricing |

---

### 1.4 End-to-End ML Lifecycle

```mermaid
flowchart LR
    A[1. Problem Definition] --> B[2. Data Collection]
    B --> C[3. EDA & Visualization]
    C --> D[4. Data Preprocessing & Feature Eng.]
    D --> E[5. Model Training & Selection]
    E --> F[6. Evaluation on Test Set]
    F --> G[7. Hyperparameter Tuning]
    G --> H[8. Serialization & Deployment]
    H -->|Monitor Drift| B
```

1. **Problem Definition:** Frame business goal as regression, classification, or clustering and choose success metrics (e.g., RMSE or F1-Score).
2. **Data Collection:** Gather CSVs, SQL tables, APIs, or synthetic data.
3. **EDA (Exploratory Data Analysis):** Check `.shape`, `.info()`, `.describe()`, distributions, correlations, class balance, and missing values.
4. **Preprocessing:** Clean nulls, encode categories, handle outliers, scale features, and split train/test sets.
5. **Model Training:** Train baseline (Linear/Logistic) and stronger models (Trees/Ensembles).
6. **Evaluation:** Evaluate strictly on unseen test/validation data.
7. **Hyperparameter Tuning:** Optimize model settings via Cross-Validation (`GridSearchCV` / `RandomizedSearchCV`).
8. **Deployment & Monitoring:** Export pipeline (`joblib`), expose via Streamlit or FastAPI, and monitor data drift.

---

## Module 2: Data Preprocessing and Feature Engineering

### 2.1 Handling Missing Values
Most algorithms (`LinearRegression`, `SVM`, `RandomForest` in older `scikit-learn`) fail on `NaN` values.

| Strategy | When to Use | Pros / Cons |
| :--- | :--- | :--- |
| **Drop Rows/Columns** | Missing in < 2% rows & dataset is huge, or > 60% of a column is null | Loses information if rows are scarce |
| **Mean Imputation** | Numerical data with symmetric (normal) distribution | Sensitive to extreme outliers |
| **Median Imputation** | Skewed numerical data or data with outliers (e.g., property area/age) | Robust to outliers |
| **Most Frequent (Mode)** | Categorical features (e.g., `Location`) | Preserves valid categories |
| **KNN / Iterative Imputer** | Missing values strongly correlate with other features | Higher compute cost |

```python
from sklearn.impute import SimpleImputer

num_imputer = SimpleImputer(strategy="median")
cat_imputer = SimpleImputer(strategy="most_frequent")
```

---

### 2.2 Feature Encoding and Dummy Variable Trap
ML models require numeric tensors; categorical strings must be encoded:

1. **Label Encoding (`LabelEncoder`):** Maps categories to integers `0, 1, 2, ...`.
   - **Warning:** Use **only** for the target variable $y$ in classification or truly ordered labels. Using it on nominal input features like `Location` (`Airoli=0, Vashi=5`) tricks Linear Regression into thinking `Vashi > Airoli` numerically.
2. **Ordinal Encoding (`OrdinalEncoder`):** Preserves explicit rank order (e.g., `Low < Medium < High` $\rightarrow$ `0, 1, 2`).
3. **One-Hot Encoding (`OneHotEncoder`):** Creates one binary column (`0`/`1`) per category.
   - **Dummy Variable Trap:** When all $k$ one-hot columns are kept, any column can be predicted from the rest ($c_1 + c_2 + \dots + c_k = 1$), causing **perfect multicollinearity** in unregularized Linear Regression.
   - **Fix:** Pass `drop="first"` in `OneHotEncoder` for unregularized linear models (or use regularized/tree models). Always set `handle_unknown="ignore"` in production so unseen categories don't crash inference.

```python
from sklearn.preprocessing import OneHotEncoder

ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
```

---

### 2.3 Feature Scaling: StandardScaler vs. MinMaxScaler

| Scaler | Formula | Output Range | Best Used When |
| :--- | :--- | :--- | :--- |
| **StandardScaler (Z-Score)** | $$z = \frac{x - \mu}{\sigma}$$ | Mean $0$, Std $1$ (unbounded) | Features roughly Gaussian or contain mild outliers; default for Linear/Logistic Regression, SVM, PCA |
| **MinMaxScaler (Normalization)** | $$x' = \frac{x - x_{\min}}{x_{\max} - x_{\min}}$$ | $[0, 1]$ | Bounded inputs needed (Neural Networks, image pixels $[0,255]$, KNN when no extreme outliers) |
| **RobustScaler** | $$x' = \frac{x - Q_2}{Q_3 - Q_1}$$ | Centered on median | Heavy outliers present |

> **Which models do NOT need feature scaling?**  
> **Tree-based models** (`DecisionTree`, `RandomForest`, `XGBoost`, `LightGBM`, `CatBoost`) split on monotonic thresholds ($x_j \le t$), so scaling leaves splits unchanged. Distance/gradient models (`KNN`, `SVM`, `K-Means`, `PCA`, `Linear/Logistic Regression`, `Neural Networks`) **require** scaling.

---

### 2.4 Outlier Detection: IQR and Z-Score

- **IQR (Interquartile Range) Method** *(non-parametric, works for skewed data)*:
  $$\text{IQR} = Q_3 - Q_1$$
  $$\text{Lower Fence} = Q_1 - 1.5 \times \text{IQR}, \qquad \text{Upper Fence} = Q_3 + 1.5 \times \text{IQR}$$
- **Z-Score Method** *(assumes approximate normal distribution)*:
  $$z = \frac{x - \mu}{\sigma}, \qquad \text{Outlier if } |z| > 3$$

---

### 2.5 Train-Test Split and Data Leakage Prevention

**Data Leakage** occurs when information from outside the training dataset (such as test-set mean, median, or category frequencies) influences model training, inflating evaluation metrics artificially.

**Golden Rule:** Fit transformers (`SimpleImputer`, `StandardScaler`, `OneHotEncoder`) **only** on `X_train` using `.fit_transform(X_train)`, and apply `.transform(X_test)` — or wrap everything inside `ColumnTransformer` + `Pipeline`.

```python
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import RandomForestRegressor

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)

num_cols = ["Area_SqFt", "Bedrooms", "Bathrooms", "Property_Age_Years"]
cat_cols = ["Location"]

preprocessor = ColumnTransformer(
    transformers=[
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore"))]), cat_cols),
    ]
)

model_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("regressor", RandomForestRegressor(n_estimators=100, random_state=42)),
])
model_pipeline.fit(X_train, y_train)
```

---

## Module 3: Supervised Learning — Regression

### 3.1 Simple and Multiple Linear Regression
Models target $y$ as a linear combination of input features:
- **Simple Linear Regression:** $\hat{y} = w_0 + w_1 x$
- **Multiple Linear Regression:** $\hat{y} = w_0 + w_1 x_1 + w_2 x_2 + \dots + w_p x_p = \mathbf{w}^T \mathbf{x} + b$

**Cost Function (Mean Squared Error):**
$$J(\mathbf{w}, b) = \frac{1}{n} \sum_{i=1}^{n} \left(y_i - \hat{y}_i\right)^2$$

**Two Ways to Solve:**
1. **OLS (Ordinary Least Squares) Closed-Form:** $\hat{\mathbf{w}} = (\mathbf{X}^T \mathbf{X})^{-1} \mathbf{X}^T \mathbf{y}$ (fast for small $p$, $O(p^3)$ inversion blows up for huge feature counts).
2. **Gradient Descent:** Iteratively updates weights opposite to the gradient with learning rate $\alpha$:
   $$w_j \leftarrow w_j - \alpha \frac{\partial J}{\partial w_j}$$

**Key Assumptions of Linear Regression:** Linearity, Independence of residuals, Homoscedasticity (constant error variance), Normality of errors, and No severe multicollinearity.

---

### 3.2 Polynomial Regression and Regularization (Ridge, Lasso, ElasticNet)

**Polynomial Regression** captures curved relationships by adding degree-$d$ features ($x, x^2, x_1 x_2, \dots$) and fitting a linear model on the expanded features (`PolynomialFeatures(degree=2)`). High degrees overfit easily unless regularized.

**Regularization** adds a penalty term to the loss function to shrink large weights and control overfitting:

| Method | Penalty Term Added to MSE | Effect on Weights | When to Use |
| :--- | :--- | :--- | :--- |
| **Ridge ($L_2$)** | $\lambda \sum_{j=1}^{p} w_j^2$ | Shrinks weights smoothly toward $0$ (never exact $0$) | Many correlated features; keep all predictors |
| **Lasso ($L_1$)** | $\lambda \sum_{j=1}^{p} |w_j|$ | Forces weak feature weights to **exact $0$** | Built-in **feature selection** (sparse models) |
| **ElasticNet** | $\lambda_1 \sum |w_j| + \lambda_2 \sum w_j^2$ | Combines sparsity ($L_1$) + grouping stability ($L_2$) | Correlated features where selection is also desired |

```python
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.preprocessing import PolynomialFeatures

poly_pipe = Pipeline([
    ("poly", PolynomialFeatures(degree=2, include_bias=False)),
    ("scaler", StandardScaler()),
    ("ridge", Ridge(alpha=1.0)),
])
```

---

### 3.3 Tree-Based Regressors (Decision Tree and Random Forest)
- **Decision Tree Regressor:** Recursively partitions feature space into axis-aligned regions $R_1, \dots, R_M$ by picking feature $j$ and threshold $t$ that minimize weighted child MSE (variance reduction). Each leaf predicts the mean $y$ of training points in that region.
  - *Pros:* Captures non-linear interactions (`Area × Location`), no scaling needed.
  - *Cons:* Single unrestricted trees overfit easily and cannot extrapolate beyond training target bounds.
- **Random Forest Regressor:** Trains $B$ decision trees on bootstrap samples with random feature subsets at each split and averages their outputs, drastically reducing variance.

---

### 3.4 Regression Evaluation Metrics

Let $y_i$ be actual values, $\hat{y}_i$ be predictions, $\bar{y}$ be the sample mean, $n$ be samples, and $p$ be features:

| Metric | Formula | Interpretation |
| :--- | :--- | :--- |
| **MAE** | $$\frac{1}{n}\sum_{i=1}^n |y_i - \hat{y}_i|$$ | Average absolute error in original units (₹ Lakhs); robust to outliers |
| **MSE** | $$\frac{1}{n}\sum_{i=1}^n (y_i - \hat{y}_i)^2$$ | Penalizes large errors quadratically; differentiable loss function |
| **RMSE** | $$\sqrt{\frac{1}{n}\sum_{i=1}^n (y_i - \hat{y}_i)^2}$$ | Standard error in original units; sensitive to large misses |
| **$R^2$ Score** | $$1 - \frac{\sum (y_i - \hat{y}_i)^2}{\sum (y_i - \bar{y})^2}$$ | Fraction of target variance explained ($1.0$ = perfect, $0$ = mean baseline) |
| **Adjusted $R^2$** | $$1 - \frac{(1 - R^2)(n - 1)}{n - p - 1}$$ | Penalizes adding useless features that don't truly improve fit |

```python
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error, root_mean_squared_error

r2 = r2_score(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)
rmse = root_mean_squared_error(y_test, y_pred)
```

---

## Module 4: Supervised Learning — Classification

### 4.1 Logistic Regression
Despite its name, **Logistic Regression** is a **linear classifier**. It computes a linear score $z = \mathbf{w}^T\mathbf{x} + b$ and maps it into a probability $p \in (0, 1)$ via the **Sigmoid function**:
$$\sigma(z) = \frac{1}{1 + e^{-z}}$$
Prediction is class $1$ if $\sigma(z) \ge 0.5$ (or a tuned threshold), else $0$.

**Cost Function — Binary Cross-Entropy (Log-Loss):**
$$J(\mathbf{w}, b) = -\frac{1}{n} \sum_{i=1}^{n} \left[ y_i \log(\hat{p}_i) + (1 - y_i) \log(1 - \hat{p}_i) \right]$$
*(MSE is non-convex for sigmoid probabilities, whereas Log-Loss is strictly convex and penalizes confident wrong predictions heavily.)*

---

### 4.2 K-Nearest Neighbors (KNN)
**KNN** is a non-parametric, **lazy learner** (no training phase; stores dataset and computes distances at inference time).
- **Distance Metrics:**
  - **Euclidean ($L_2$):** $d(\mathbf{a}, \mathbf{b}) = \sqrt{\sum_{j=1}^p (a_j - b_j)^2}$
  - **Manhattan ($L_1$):** $d(\mathbf{a}, \mathbf{b}) = \sum_{j=1}^p |a_j - b_j|$
- **Choosing $K$:**
  - Very small $K$ (e.g., $K=1$) $\rightarrow$ noisy decision boundary (**overfitting**).
  - Very large $K$ $\rightarrow$ overly smooth boundary (**underfitting**).
  - Use odd $K$ for binary problems to avoid ties, tune $K$ with Cross-Validation, and **always scale features**.

---

### 4.3 Support Vector Machines (SVM)
**SVM** finds the **maximum-margin hyperplane** $\mathbf{w}^T\mathbf{x} + b = 0$ separating classes:
$$\text{Margin} = \frac{2}{\|\mathbf{w}\|}$$
Points lying directly on the margin boundaries are **Support Vectors**; moving non-support vectors does not change the decision boundary.

- **Soft Margin ($C$):** Controls margin width vs. misclassification penalty. Large $C$ = narrow margin, fewer training errors (risk of overfit); small $C$ = wider margin, higher tolerance for slack.
- **Kernel Trick:** Implicitly maps non-linearly separable data into higher dimensions via kernel $K(\mathbf{x}_i, \mathbf{x}_j) = \phi(\mathbf{x}_i)^T \phi(\mathbf{x}_j)$ without computing $\phi(\mathbf{x})$ explicitly:
  - **Linear:** $K(\mathbf{x}_i, \mathbf{x}_j) = \mathbf{x}_i^T \mathbf{x}_j$ (great for high-dimensional sparse text)
  - **Polynomial:** $K(\mathbf{x}_i, \mathbf{x}_j) = (\gamma \mathbf{x}_i^T \mathbf{x}_j + r)^d$
  - **RBF (Gaussian):** $K(\mathbf{x}_i, \mathbf{x}_j) = \exp(-\gamma \|\mathbf{x}_i - \mathbf{x}_j\|^2)$ ($\gamma$ controls reach of a single point)

---

### 4.4 Naive Bayes
Applies **Bayes' Theorem** with the "naive" assumption that all features are **conditionally independent** given the class $y$:
$$P(y \mid x_1, \dots, x_p) \propto P(y) \prod_{j=1}^{p} P(x_j \mid y)$$

| Variant | Data Type | Typical Use Case |
| :--- | :--- | :--- |
| **GaussianNB** | Continuous features (assumed Gaussian per class) | Tabular numeric classification |
| **MultinomialNB** | Discrete counts / TF-IDF frequencies | Spam filtering, news topic classification |
| **BernoulliNB** | Binary $0/1$ features | Presence/absence word indicators |

---

### 4.5 Classification Evaluation Metrics and ROC-AUC

**Confusion Matrix (Binary):**

| | Predicted Negative (`0`) | Predicted Positive (`1`) |
| :--- | :---: | :---: |
| **Actual Negative (`0`)** | **TN** (True Negative) | **FP** (False Positive / Type I Error) |
| **Actual Positive (`1`)** | **FN** (False Negative / Type II Error) | **TP** (True Positive) |

- **Accuracy:** $\frac{TP + TN}{TP + TN + FP + FN}$ *(Misleading on imbalanced classes! E.g., 99% accuracy when 99% of emails are non-spam.)*
- **Precision:** $\frac{TP}{TP + FP}$ — *"Of all predicted positives, how many are truly positive?"* (Critical when **FP** is costly, e.g., spam filter blocking important mail).
- **Recall (Sensitivity / TPR):** $\frac{TP}{TP + FN}$ — *"Of all actual positives, how many did we catch?"* (Critical when **FN** is costly, e.g., cancer screening or fraud detection).
- **F1-Score:** Harmonic mean of Precision and Recall:
  $$F_1 = 2 \cdot \frac{\text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}}$$
- **ROC-AUC Curve:** Plots **True Positive Rate (Recall)** vs. **False Positive Rate** ($\frac{FP}{FP+TN}$) across all probability thresholds $\tau \in [0, 1]$. **AUC = 1.0** is perfect; **AUC = 0.5** is random guessing.

```python
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score

clf = Pipeline([("sc", StandardScaler()), ("lr", LogisticRegression())])
clf.fit(X_train, y_train)
y_pred = clf.predict(X_test)
y_prob = clf.predict_proba(X_test)[:, 1]
print(classification_report(y_test, y_pred))
print("ROC-AUC:", roc_auc_score(y_test, y_prob))
```

---

## Module 5: Ensemble Learning and Boosting

### 5.1 Bagging vs. Boosting Intuition

```text
BAGGING (Parallel — Reduces Variance):
  Data ──┬── Bootstrap Sample 1 ──▶ Tree 1 ──┐
         ├── Bootstrap Sample 2 ──▶ Tree 2 ──┼──▶ Average / Majority Vote
         └── Bootstrap Sample B ──▶ Tree B ──┘

BOOSTING (Sequential — Reduces Bias):
  Data ──▶ Tree 1 ──▶ Errors/Residuals ──▶ Tree 2 ──▶ Residuals ──▶ Tree 3 ──▶ Weighted Sum
```

| Aspect | Bagging (e.g., Random Forest) | Boosting (e.g., Gradient Boosting, XGBoost) |
| :--- | :--- | :--- |
| **Training Order** | Parallel & independent | Sequential (each tree corrects prior errors) |
| **Primary Effect** | Reduces **Variance** (prevents overfitting) | Reduces **Bias** (improves underfitting/accuracy) |
| **Tree Depth** | Deep, low-bias trees | Shallow, weak-learner trees (`max_depth=3..8`) |
| **Overfitting Risk** | Low (more trees $\neq$ overfitting) | Moderate if learning rate / trees aren't tuned |

---

### 5.2 Random Forest
Combines **Bagging** (sampling $n$ rows with replacement) with **Feature Subsampling** (considering only $\sqrt{p}$ features for classification or $p/3$ or all $p$ for regression at each split). Decorrelating the trees ensures strong predictors don't make every tree look identical.

---

### 5.3 Gradient Boosting, XGBoost, LightGBM, and CatBoost

**Gradient Boosting** fits each new tree $h_m(x)$ to the negative gradient (pseudo-residuals) of the loss function from the current ensemble:
$$F_m(x) = F_{m-1}(x) + \eta \, h_m(x)$$
where $\eta$ is the **learning rate** (shrinkage).

| Library | Split / Tree Growth Strategy | Standout Features | Best Used When |
| :--- | :--- | :--- | :--- |
| **GradientBoosting** (`sklearn`) | Exact greedy level-wise splits | Built into `scikit-learn`, simple baseline | Small-to-medium datasets (< 10k rows) |
| **XGBoost** | Level-wise (depth-wise) + second-order Taylor gradients | $L_1/L_2$ leaf regularization, native missing handling, parallel | General tabular competitions & production |
| **LightGBM** | **Leaf-wise** (best-first) + Histogram binning + GOSS/EFB | Extremely fast & memory-efficient | Large tabular datasets (100k+ rows) |
| **CatBoost** | **Symmetric (oblivious) trees** | Native ordered target encoding for categorical columns | Datasets rich in categorical features |

```python
from sklearn.ensemble import GradientBoostingRegressor

gbr = GradientBoostingRegressor(n_estimators=200, learning_rate=0.05, max_depth=4, random_state=42)
gbr.fit(X_train, y_train)
```

---

## Module 6: Unsupervised Learning

### 6.1 Clustering: K-Means, Hierarchical, and DBSCAN

1. **K-Means Clustering:**
   - Minimizes **Within-Cluster Sum of Squares (WCSS / Inertia)**:
     $$\text{WCSS} = \sum_{k=1}^{K} \sum_{\mathbf{x}_i \in C_k} \|\mathbf{x}_i - \boldsymbol{\mu}_k\|^2$$
   - **Algorithm:** Initialize $K$ centroids (`k-means++`) $\rightarrow$ Assign points to nearest centroid $\rightarrow$ Recompute centroids $\rightarrow$ Repeat until convergence.
   - **Choosing $K$:**
     - **Elbow Method:** Plot WCSS vs. $K$; pick the bend ("elbow") where marginal gain drops sharply.
     - **Silhouette Score** $\in [-1, 1]$: $s = \frac{b - a}{\max(a, b)}$ ($a$ = intra-cluster distance, $b$ = nearest-cluster distance). Higher is better.

2. **Hierarchical Clustering:**
   - **Agglomerative (Bottom-Up):** Starts with each point as its own cluster and merges closest pairs (using Single, Complete, Average, or Ward linkage) into a **Dendrogram**. Cut the tree horizontally to choose $K$.

3. **DBSCAN (Density-Based Spatial Clustering):**
   - Groups points packed closely within radius `eps` having at least `min_samples` neighbors.
   - *Strengths:* Finds arbitrary (non-spherical) shapes, automatically flags outliers as **noise (`-1`)**, and doesn't require specifying $K$ upfront.

```python
from sklearn.cluster import KMeans, DBSCAN
from sklearn.metrics import silhouette_score

kmeans = KMeans(n_clusters=3, init="k-means++", random_state=42)
labels = kmeans.fit_predict(X_scaled)
print("Silhouette:", silhouette_score(X_scaled, labels))
```

---

### 6.2 Dimensionality Reduction: PCA and t-SNE

1. **PCA (Principal Component Analysis):**
   - Linear orthogonal transformation that projects $p$ correlated features onto $k \ll p$ uncorrelated **Principal Components** capturing maximum variance.
   - **Math Steps:** Standardize $X$ $\rightarrow$ Compute Covariance Matrix $\Sigma = \frac{1}{n-1} X^T X$ $\rightarrow$ Find Eigenvectors (principal directions) & Eigenvalues (variance explained along each direction) $\rightarrow$ Keep top $k$ components explaining e.g. 95% variance.

2. **t-SNE (t-Distributed Stochastic Neighbor Embedding):**
   - Non-linear probabilistic technique that preserves local neighborhood similarities in **2D/3D** strictly for **visualization** (do *not* feed t-SNE outputs into downstream classifiers or assume global distances are exact).

```python
from sklearn.decomposition import PCA

pca = PCA(n_components=0.95, random_state=42)  # Retain 95% variance
X_reduced = pca.fit_transform(X_scaled)
```

---

## Module 7: Model Optimization and Advanced Concepts

### 7.1 Bias-Variance Tradeoff (Underfitting vs. Overfitting)

$$\text{Expected Test Error} = \text{Bias}^2 + \text{Variance} + \text{Irreducible Noise}$$

| Condition | Training Error | Validation/Test Error | Cause | How to Fix |
| :--- | :---: | :---: | :--- | :--- |
| **Underfitting (High Bias)** | High | High | Model too simple to learn signal | Use complex model (Tree/RF/XGBoost), add polynomial/interaction features, reduce regularization ($\lambda$) |
| **Good Fit** | Low | Low | Balanced complexity | Keep model; deploy |
| **Overfitting (High Variance)** | Very Low | High | Model memorized noise | Get more data, simplify model (`max_depth` $\downarrow$), increase regularization ($L_1/L_2$), use Bagging/Dropout |

---

### 7.2 Cross-Validation (K-Fold and Stratified K-Fold)
A single 80/20 split depends on luck of the draw. **$K$-Fold Cross-Validation** splits training data into $K$ equal folds (typically $K=5$ or $10$), trains on $K-1$ folds, validates on the remaining fold, repeats $K$ times, and averages the scores.
- **Stratified $K$-Fold:** Preserves the exact class ratio in every fold — mandatory for **classification**, especially with imbalanced datasets.

```python
from sklearn.model_selection import StratifiedKFold, cross_val_score

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scores = cross_val_score(clf, X, y, cv=skf, scoring="f1")
```

---

### 7.3 Hyperparameter Tuning (GridSearchCV vs. RandomizedSearchCV)
- **Parameters** are learned during `.fit()` (e.g., linear weights $w$, tree split thresholds).
- **Hyperparameters** are set before training (e.g., `n_estimators`, `max_depth`, `C`, `alpha`).

| Method | Search Strategy | Best Used When |
| :--- | :--- | :--- |
| **GridSearchCV** | Exhaustively tests every combination in the parameter grid | Small search space; need guaranteed exhaustive check |
| **RandomizedSearchCV** | Samples `n_iter` random combinations from distributions | Large search space; much faster under compute budget |

```python
from sklearn.model_selection import RandomizedSearchCV

param_dist = {"regressor__n_estimators": [50, 100, 200], "regressor__max_depth": [None, 8, 15]}
search = RandomizedSearchCV(model_pipeline, param_distributions=param_dist, n_iter=5, cv=5, scoring="r2", random_state=42)
search.fit(X_train, y_train)
```

---

### 7.4 Handling Imbalanced Datasets
When one class dominates (e.g., 98% legitimate transactions vs. 2% fraud):
1. **Use Proper Metrics:** Never rely on Accuracy; use **Precision, Recall, F1-Score, PR-AUC, or ROC-AUC**.
2. **Class Weights:** Pass `class_weight="balanced"` in Logistic Regression / Random Forest / SVM so minority-class errors are penalized proportionally higher.
3. **Resampling (inside CV folds ONLY to prevent leakage!):**
   - **Random Undersampling:** Drops majority samples (risks losing useful signal).
   - **SMOTE (Synthetic Minority Over-sampling Technique):** Generates synthetic minority examples by interpolating along line segments between $K$ nearest minority neighbors.
4. **Threshold Tuning:** Lower decision threshold from `0.50` to e.g. `0.25` to prioritize Recall over Precision.

---

### 7.5 Model Serialization and Deployment Basics
Never save only the raw estimator if preprocessing was applied — serialize the **entire `Pipeline`** (`ColumnTransformer` + model) so inference accepts raw inputs directly.

- **`joblib` vs. `pickle`:** `joblib` is faster and more compact for objects containing large NumPy arrays (like Random Forest trees).
- **Cross-Version Caution:** Pickled models can break across major `scikit-learn` upgrades (e.g., `1.6.x` $\rightarrow$ `1.9.x`). Pin dependencies or include a deterministic fallback training routine in production (`app.py`).

```python
import joblib

joblib.dump(model_pipeline, "house_price_model.pkl")
loaded_pipeline = joblib.load("house_price_model.pkl")
```

- **Deployment Patterns:**
  - **Streamlit (`app.py`):** Rapid interactive data/ML web apps deployed on Streamlit Community Cloud.
  - **FastAPI:** High-performance REST JSON microservice (`/predict` endpoint) with Pydantic schema validation and Docker.

---

## Module 8: Quick Cheat Sheet and Top 25 Viva / Interview Q&A

### 8.1 Master Algorithm Comparison Table

| Algorithm | Task Type | Pros | Cons | Requires Scaling? | Key Hyperparameters |
| :--- | :--- | :--- | :--- | :---: | :--- |
| **Linear Regression** | Regression | Fast, interpretable, closed-form | Assumes linearity; sensitive to outliers | Yes (for GD/Reg) | `fit_intercept`, `alpha` (Ridge/Lasso) |
| **Logistic Regression** | Classification | Calibrated probabilities, fast baseline | Linear decision boundary | Yes | `C`, `penalty`, `class_weight` |
| **KNN** | Reg / Clf | Simple, non-parametric, zero training cost | Slow inference ($O(n)$), curse of dimensionality | **Yes** | `n_neighbors` ($K$), `metric`, `weights` |
| **SVM** | Reg / Clf | Effective in high dimensions, kernel trick | Slow on large $n$ ($>50$k), no direct probabilities | **Yes** | `C`, `kernel`, `gamma` |
| **Naive Bayes** | Classification | Ultra-fast, great on sparse text & small data | Strong feature independence assumption | No (Gaussian uses stats) | `var_smoothing`, `alpha` |
| **Decision Tree** | Reg / Clf | Intuitive rules, handles non-linearities | High variance / easily overfits | **No** | `max_depth`, `min_samples_split`, `min_samples_leaf` |
| **Random Forest** | Reg / Clf | Accurate, low variance, feature importance | Larger memory footprint, slower than single tree | **No** | `n_estimators`, `max_depth`, `max_features` |
| **XGBoost / LightGBM** | Reg / Clf | State-of-the-art on tabular data, regularized | Sensitive to hyperparameter tuning | **No** | `n_estimators`, `learning_rate`, `max_depth`, `subsample` |
| **K-Means** | Clustering | Fast, scales well ($O(nKt)$) | Must pre-pick $K$, struggles with non-spherical shapes | **Yes** | `n_clusters`, `init="k-means++"` |
| **DBSCAN** | Clustering | Arbitrary shapes, detects noise (`-1`) | Struggles with varying cluster densities | **Yes** | `eps`, `min_samples` |
| **PCA** | Dim. Reduction | Removes multicollinearity, speeds up training | Linear only; components lose human interpretability | **Yes** | `n_components` |

---

### 8.2 Top 25 ML Viva and Interview Questions

1. **What is the difference between AI, Machine Learning, and Deep Learning?**  
   AI is the broad field of building intelligent systems; ML is a subset of AI where systems learn patterns from data; Deep Learning is a subset of ML using multi-layered artificial neural networks to automatically extract hierarchical features from unstructured data (images, audio, text).

2. **Why do we split data into Training, Validation, and Test sets?**  
   The Training set fits model parameters, the Validation set (or Cross-Validation) tunes hyperparameters and selects models, and the Test set stays completely unseen until the very end to give an unbiased estimate of real-world generalization.

3. **What is Data Leakage, and how do you prevent it?**  
   Data leakage happens when test/future information leaks into training (e.g., scaling or imputing before `train_test_split`, or using target-derived features). Prevent it by splitting first and fitting all preprocessing inside a Scikit-Learn `Pipeline`.

4. **Explain the Bias-Variance Tradeoff.**  
   Bias is error from overly simplistic assumptions (underfitting); Variance is sensitivity to small fluctuations in training data (overfitting). Total test error balances both—increasing model complexity lowers bias but raises variance.

5. **When should you use Median instead of Mean imputation?**  
   Use Median when the numerical feature is skewed or contains outliers, because extreme values pull the Mean strongly whereas the Median remains stable.

6. **Why does Linear Regression fail with Label Encoding on nominal categories, and what is the Dummy Variable Trap?**  
   Label Encoding assigns arbitrary integers (`0, 1, 2`), tricking linear models into assuming false ordering (`2 > 1 > 0`). One-Hot Encoding solves this, but keeping all $k$ columns causes perfect multicollinearity ($c_1 + \dots + c_k = 1$), known as the Dummy Variable Trap—solved by dropping one column (`drop="first"`) or using regularization.

7. **Why don't Decision Trees or Random Forests require feature scaling?**  
   Tree splits evaluate monotonic thresholds on one feature at a time ($x_j \le t$). Multiplying or shifting a column by a constant never changes the relative ordering of values, so the exact same split points are chosen.

8. **Compare $L_1$ (Lasso) vs. $L_2$ (Ridge) regularization.**  
   $L_2$ adds $\lambda \sum w_j^2$, shrinking correlated weights smoothly toward zero without eliminating them. $L_1$ adds $\lambda \sum |w_j|$, whose diamond-shaped constraint pushes weak coefficients to **exact zero**, performing automatic feature selection.

9. **Why is MSE not used as the cost function for Logistic Regression?**  
   Passing the non-linear Sigmoid function inside MSE creates a **non-convex** loss surface with many local minima, whereas Binary Cross-Entropy (Log-Loss) is **convex**, guaranteeing gradient descent converges to the global minimum.

10. **What is the difference between $R^2$ and Adjusted $R^2$?**  
    Ordinary $R^2$ never decreases when you add more features—even random noise. Adjusted $R^2$ penalizes the feature count $p$ and increases only if a new feature improves the model more than expected by chance.

11. **When do you prefer MAE over RMSE (or vice versa)?**  
    Prefer **MAE** when all errors should be weighted linearly and outliers shouldn't dominate. Prefer **RMSE** when large errors are disproportionately dangerous and must be heavily penalized.

12. **How does Random Forest prevent trees from becoming identical?**  
    Two mechanisms: **Bagging** (each tree trains on a random bootstrap sample with replacement) and **Feature Randomness** (each split only considers a random subset of features, e.g., $\sqrt{p}$).

13. **Explain the core difference between Bagging and Boosting.**  
    Bagging builds independent deep trees in parallel and averages them to reduce **variance**. Boosting builds shallow trees sequentially where each tree fits the residual errors of prior trees to reduce **bias**.

14. **How do XGBoost, LightGBM, and CatBoost differ?**  
    XGBoost grows trees depth-wise with exact/histogram splits and explicit $L_1/L_2$ regularization; LightGBM grows trees leaf-wise for maximum speed on massive datasets; CatBoost uses symmetric trees with ordered encoding tailored for categorical features.

15. **Why is Accuracy a bad metric for imbalanced datasets? What should you use instead?**  
    If 99% of samples are negative, a naive model predicting all zeros gets 99% accuracy while catching zero positives. Use **Precision, Recall, F1-Score, PR-AUC, or ROC-AUC** instead.

16. **Give a real-world example where High Precision matters more than Recall, and vice versa.**  
    High **Precision** matters in spam filtering or YouTube kids content moderation (false positives block valid emails/videos). High **Recall** matters in cancer screening or fraud detection (missing a true positive is far more costly than an extra manual check).

17. **What does ROC-AUC represent intuitively?**  
    AUC is the probability that the model assigns a higher predicted score to a randomly chosen positive instance than to a randomly chosen negative instance, across all classification thresholds.

18. **How does the SVM Kernel Trick work?**  
    Instead of explicitly computing expensive high-dimensional coordinates $\phi(\mathbf{x})$, a kernel function $K(\mathbf{x}_i, \mathbf{x}_j)$ directly computes the dot product $\phi(\mathbf{x}_i)^T \phi(\mathbf{x}_j)$ in original space, enabling non-linear decision boundaries cleanly.

19. **Why is Naive Bayes called "naive", and why does it still work well in text classification?**  
    It assumes every feature is conditionally independent given the class—rarely true in reality. However, in high-dimensional Bag-of-Words/TF-IDF tasks, class probability rankings remain surprisingly accurate and training is $O(n \cdot p)$.

20. **How do you pick $K$ in K-Means Clustering?**  
    Use the **Elbow Method** (look for the bend where WCSS reduction slows sharply), the **Silhouette Score** (maximize cohesion vs. separation), and domain requirements.

21. **How does DBSCAN handle outliers differently from K-Means?**  
    K-Means forces every point into its nearest cluster, pulling centroids toward outliers. DBSCAN only clusters dense regions and labels isolated low-density points as noise (`-1`).

22. **What is PCA, and must features be scaled before running it?**  
    PCA finds orthogonal directions (Principal Components) of maximum variance via covariance matrix eigendecomposition. Yes, features **must** be standardized (`StandardScaler`) first; otherwise a large-scale variable like `Area_SqFt` dominates variance simply due to its units.

23. **Compare `GridSearchCV` and `RandomizedSearchCV`.**  
    `GridSearchCV` tests every possible combination in a discrete grid (thorough but exponential cost). `RandomizedSearchCV` samples a fixed budget `n_iter` from distributions, finding near-optimal hyperparameters much faster when only a few parameters matter most.

24. **How does SMOTE work, and what mistake do beginners make with it?**  
    SMOTE creates synthetic minority points by interpolating between a minority sample and its nearest minority neighbors. **Common mistake:** applying SMOTE *before* train-test split or cross-validation, which leaks synthetic near-duplicates into validation folds and inflates scores.

25. **Why should you save a Scikit-Learn `Pipeline` with `joblib` instead of just saving the model?**  
    Saving the full `Pipeline` bundles imputation, scaling, and encoding together with the model, guaranteeing identical transformations at inference time and eliminating train-serving skew.
