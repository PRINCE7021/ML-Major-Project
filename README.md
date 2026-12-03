# 🏠 House Price Prediction System Using Machine Learning

**Case Study No. 183** · B.Tech CSE 2025–29 (Semester III)  
**Course:** Machine Learning Fundamentals (Supervised Learning – Regression | CO5)  
**Institution:** ITM Skills University, Kharghar  
**Author:** Prince Singh ([@PRINCE7021](https://github.com/PRINCE7021))

---

## 📌 Overview
This capstone project implements an end-to-end Machine Learning regression pipeline to estimate residential property prices across six Navi Mumbai nodes (**Kharghar, Airoli, Vashi, Nerul, Panvel, Belapur**) based on property size, bedrooms, bathrooms, location, and age. The best-performing pipeline is serialized with `joblib` and served through an interactive **Streamlit** web application.

- **GitHub Repository:** [PRINCE7021/ML-Major-Project](https://github.com/PRINCE7021/ML-Major-Project)
- **Live App:** [Streamlit Community Cloud App](https://ml-major-project-ubezyxayqfl8txrftjbsbg.streamlit.app/)
- **Executive Report:** [Project_Report.pdf](Project_Report.pdf)

---

## 📊 Model Comparison

Evaluated on an 80/20 train-test split (`random_state=42`) over 950 records:

| Model | $R^2$ Score | MAE (₹ Lakhs) | RMSE (₹ Lakhs) |
| :--- | :---: | :---: | :---: |
| **Random Forest Regressor (`n_estimators=100`)** | **0.9961** | **7.36** | **9.18** |
| Decision Tree Regressor | 0.9917 | 10.75 | 13.43 |
| Linear Regression | 0.9700 | 19.55 | 25.48 |

**Why Random Forest?** It achieves the highest $R^2$ and lowest error by capturing non-linear interactions between location premiums, area, and age depreciation while avoiding single-tree overfitting.

---

## 🖼️ Demo Screenshots

### 1. Kharghar 2 BHK Prediction
![Kharghar 2 BHK Prediction](screenshots/demo_1_kharghar_2bhk.png)

### 2. Vashi 4 BHK Prediction
![Vashi 4 BHK Prediction](screenshots/demo_2_vashi_4bhk.png)

### 3. Model Comparison & Feature Drivers
![Model Comparison](screenshots/demo_3_model_comparison.png)

---

## 📁 Project Structure
```text
ml-major-project/
├── app.py                  # Interactive Streamlit web application
├── generate_dataset.py     # Synthetic housing dataset generator (950 records)
├── housing_data.csv        # Generated dataset with ~2% intentional missing values
├── model_training.ipynb    # Executed Jupyter Notebook (EDA, Pipeline, Training, Evaluation)
├── house_price_model.pkl   # Serialized Scikit-Learn Pipeline (Random Forest)
├── requirements.txt        # Streamlit Community Cloud dependencies
├── Project_Report.md       # 1-page executive report source
├── Project_Report.pdf      # Formatted 1-page executive PDF report
├── screenshots/            # Automated high-resolution app screenshots
└── README.md               # Project documentation
```

---

## 🚀 Local Setup & Usage

1. **Clone the repository:**
   ```bash
   git clone https://github.com/PRINCE7021/ML-Major-Project.git
   cd ML-Major-Project
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the Streamlit app:**
   ```bash
   streamlit run app.py
   ```
