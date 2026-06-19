# Mental-Health-Dashboard-with-AI-Predictions-
Interactive Power BI dashboard for healthcare data analysis, evaluating actual vs. Machine Learning predictions on mental health outcomes

# Mental Health Predictive Analytics & BI Dashboard

An end-to-end Healthcare Data Science and Analytics project leveraging Machine Learning and Business Intelligence to analyze behavioral factors and predict mental health treatment needs across a massive population.

---

## Project Overview
Mental health conditions often go unaddressed due to delayed recognition of behavioral risk factors. This project aims to bridge the gap between clinical domain knowledge and predictive analytics by analyzing a dataset of **260,000+ records** (sourced from Kaggle). 

The pipeline includes data preprocessing, training a machine learning model to classify individuals who require mental health intervention, and deploying those predictions into an interactive, executive-ready Power BI dashboard to evaluate model performance visually.

---

## Interactive Dashboard Showcase
> *Below is a preview of the interactive Power BI dashboard tracking actual patient demographics vs. AI-generated treatment predictions.*

<img width="822" height="462" alt="Screenshot 2026-06-19 192536" src="https://github.com/user-attachments/assets/5797308a-db07-4d27-b9db-86b06385a625" />


---

## Tech Stack & Architecture
* **Data Engineering & Preprocessing:** Python (`Pandas`, `NumPy`)
* **Machine Learning & Modeling:** Python (`Scikit-Learn`), `LogisticRegression`
* **Data Visualization & BI:** `Power BI Desktop`, `Power Query` (Data transformations, replacing values, text conversions)

---

##  Key Insights & Methodology

### 1. Machine Learning Pipeline
* Categorical features and survey responses were cleaned and encoded via Python.
* A baseline `LogisticRegression` model was trained, successfully achieving a **70% accuracy rate** in mapping behavioral indicators to clinical treatment needs.

### 2. Power BI Deployment & Error Analysis
Instead of keeping the model locked in a Jupyter notebook, predictions were extracted and mapped alongside actual outcomes into a **100% Stacked Column Chart** to analyze error boundaries:
* **True Positives & Negatives:** The model successfully captures the predominant bulk of correct classes (~184K cases).
* **False Positives (Misclassification Type I):** ~39K cases where individuals didn't require treatment but the AI predicted they did.
* **False Negatives (Misclassification Type II):** ~39K cases where individuals clinically required treatment but the model missed them. This highlight the real-world complexity of behavioral health tracking.

### 3. Demographic & Occupational Trends
* An analysis of actual treatment needs by occupation reveals that **Housewives** and **Healthcare workers** represent the highest brackets seeking mental health support within this dataset.

---

## Repository Structure
* `/data` - Contains references to the Kaggle mental health dataset.
* `/notebooks_or_scripts` - Python code for data cleansing, engineering, and predictive modeling.
* `/dashboard` - The `.pbix` Power BI template file.

---
 Future Enhancements
To push the baseline 70% accuracy further, next steps include implementing non-linear ensemble models like **Random Forest** or **XGBoost** to capture complex, overlapping psychological variables and reduce False Negatives in clinical forecasting.
