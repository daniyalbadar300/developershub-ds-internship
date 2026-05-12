# DevelopersHub Data Science & Analytics Internship

## Project Overview

This repository contains a comprehensive data science internship program with 5 practical tasks covering exploratory data analysis, statistical modeling, predictive analytics, and business insights. Each task focuses on real-world datasets to develop data science competencies.

---

## Project Structure

```
developershub-ds-internship/
├── Task1_Iris_EDA/
│   └── task1_iris_eda.ipynb
├── Task2_Credit_Risk/
│   └── task2_credit_risk.ipynb
├── Task3_Customer_Churn/
│   └── task3_customer_churn.ipynb
├── Task4_Insurance/
│   └── task4_insurance.ipynb
├── Task5_Personal_Loan/
│   └── task5_personal_loan.ipynb
└── README.md
```

---

## Task Descriptions

### **Task 1: Iris Exploratory Data Analysis (EDA)**
**File:** `Task1_Iris_EDA/task1_iris_eda.ipynb`

**Objective:** Master foundational EDA techniques on the classic Iris dataset.

**Key Activities:**
- Dataset loading and structure inspection
- Statistical summary and data quality checks
- Distribution analysis via histograms
- Feature relationships with scatter plots
- Species comparison using box plots
- Comprehensive pair plot visualization

**Key Findings:**
- Setosa is clearly separable from other species using petal dimensions
- Versicolor and Virginica show some overlap
- Petal features provide stronger species separation than sepal features
- No missing values in the dataset

**Dataset Source:** Built-in with Seaborn library

---

### **Task 2: Credit Risk Analysis**
**File:** `Task2_Credit_Risk/task2_credit_risk.ipynb`

**Objective:** Identify factors contributing to credit risk and build predictive insights for lending decisions.

**Key Activities:**
- Credit risk data exploration and cleaning
- Statistical profiling of risk categories
- Feature correlation analysis
- Risk factor identification
- Predictive modeling setup (Random Forest Classifier)
- Model performance evaluation

**Topics Covered:**
- Classification metrics (precision, recall, F1-score)
- Confusion matrix interpretation
- ROC-AUC analysis
- Feature importance ranking

**Dataset:** Credit risk modeling data (requires external CSV)

---

### **Task 3: Customer Churn Analysis**
**File:** `Task3_Customer_Churn/task3_customer_churn.ipynb`

**Objective:** Analyze customer attrition patterns and predict churn risk for retention strategies.

**Key Activities:**
- Churn rate calculation and visualization
- Demographic and behavioral profiling
- Feature relationships with churn status
- Correlation analysis for churn drivers
- Customer segmentation insights
- Churn prediction modeling

**Business Insights:**
- Churn rate distribution analysis
- Key churn factors identification
- Customer retention recommendations
- RFM (Recency, Frequency, Monetary) considerations

**Dataset:** Customer churn data (requires external CSV)

---

### **Task 4: Insurance Data Analysis**
**File:** `Task4_Insurance/task4_insurance.ipynb`

**Objective:** Understand insurance premium patterns and customer segmentation for market strategy.

**Key Activities:**
- Insurance dataset exploration
- Premium distribution analysis
- Demographic characteristic analysis
- Feature correlation assessment
- Unsupervised learning (K-Means clustering)
- Elbow method for optimal clusters

**Analysis Focus:**
- Premium pricing patterns
- Customer demographic segments
- Risk factor analysis
- Geographic or policy type breakdowns
- Customer lifetime value estimation

**Dataset:** Insurance policy and claims data (requires external CSV)

---

### **Task 5: Personal Loan Acceptance Prediction**
**File:** `Task5_Personal_Loan/task5_personal_loan.ipynb`

**Objective:** Predict personal loan acceptance and identify high-value customer segments.

**Key Activities:**
- Personal loan dataset loading and cleaning
- Acceptance rate analysis by demographics
- Income and credit profile visualization
- Education-based acceptance patterns
- Feature scaling and preparation
- Logistic Regression and Decision Tree modeling
- Model comparison and evaluation
- Feature importance analysis

**Key Findings:**
- ~9.6% loan acceptance rate
- Income is the strongest predictor
- Education level positively correlates with acceptance
- Higher credit card spending indicates acceptance likelihood
- Decision Tree: ~98% accuracy
- Logistic Regression: ~91% accuracy

**Dataset Source:** [Kaggle - Bank Personal Loan Modeling](https://www.kaggle.com/datasets/teertha/personal-loan-modeling)

---

## Installation & Setup

### Prerequisites
- Python 3.7+
- Jupyter Notebook or JupyterLab
- pip or conda package manager

### Install Required Libraries

```bash
pip install pandas numpy matplotlib seaborn scikit-learn scipy
```

Or using conda:

```bash
conda install -c conda-forge pandas numpy matplotlib seaborn scikit-learn scipy
```

### For Specific Tasks

**Task 1:** No additional setup required (Seaborn has built-in Iris dataset)

**Tasks 2-5:** Download datasets and place them in respective task directories:
- `Task2_Credit_Risk/` - Requires `credit_risk_data.csv`
- `Task3_Customer_Churn/` - Requires `customer_churn_data.csv`
- `Task4_Insurance/` - Requires `insurance_data.csv`
- `Task5_Personal_Loan/` - Requires `Bank_Personal_Loan_Modelling.csv`

---

## Running the Notebooks

### Option 1: Jupyter Notebook
```bash
jupyter notebook
```
Navigate to the desired task folder and open the `.ipynb` file.

### Option 2: JupyterLab
```bash
jupyter lab
```

### Option 3: VS Code
1. Open the project in VS Code
2. Install the Jupyter extension if not already installed
3. Open any `.ipynb` file and click "Run All" or execute cells individually

---

## Key Skills & Techniques

### Data Analysis & Visualization
- ✅ Exploratory Data Analysis (EDA)
- ✅ Statistical summaries and distributions
- ✅ Correlation and covariance analysis
- ✅ Data visualization with Matplotlib & Seaborn
- ✅ Pair plots and relationship matrices

### Data Preprocessing
- ✅ Missing value handling
- ✅ Duplicate detection and removal
- ✅ Outlier identification
- ✅ Feature scaling (StandardScaler)
- ✅ Categorical encoding (LabelEncoder)

### Machine Learning
- ✅ Train-test split and stratification
- ✅ Logistic Regression
- ✅ Decision Tree Classification
- ✅ Random Forest Classifier
- ✅ K-Means Clustering

### Model Evaluation
- ✅ Accuracy, Precision, Recall, F1-Score
- ✅ Confusion Matrix
- ✅ ROC-AUC curves
- ✅ Classification Reports
- ✅ Feature Importance Analysis

---

## Learning Outcomes

After completing all 5 tasks, you will be proficient in:

1. **EDA Mastery:** Comprehensive data exploration and visualization techniques
2. **Business Analytics:** Translating data insights into actionable business recommendations
3. **Predictive Modeling:** Building and evaluating classification models
4. **Customer Analytics:** Churn prediction, segmentation, and lifetime value analysis
5. **Risk Assessment:** Credit and default risk modeling
6. **Presentation Skills:** Communicating findings through visualizations and reports

---

## Tips & Best Practices

### Code Organization
- Keep each analysis section clearly separated with markdown headers
- Use descriptive variable names for clarity
- Add comments explaining complex logic

### Visualization
- Always include titles, labels, and legends on plots
- Use appropriate color palettes for category distinction
- Consider the audience when choosing visualization types

### Model Development
- Always split data into training and testing sets
- Scale features when using distance-based algorithms
- Compare multiple models before selecting the best
- Document assumptions and limitations

### Documentation
- Write clear objective statements for each section
- Explain findings in business context
- Include data sources and version information
- Note any preprocessing steps and their rationale

---

## Datasets & Sources

| Task | Dataset | Source | Records | Features |
|------|---------|--------|---------|----------|
| Task 1 | Iris Dataset | Seaborn Built-in | 150 | 4 + target |
| Task 2 | Credit Risk | External CSV | TBD | TBD |
| Task 3 | Customer Churn | External CSV | TBD | TBD |
| Task 4 | Insurance | External CSV | TBD | TBD |
| Task 5 | Personal Loan | Kaggle | 5,000 | 12 + target |

---

## Troubleshooting

### Common Issues

**Issue:** `ModuleNotFoundError: No module named 'pandas'`
- **Solution:** Install missing packages with `pip install pandas`

**Issue:** Data file not found
- **Solution:** Ensure CSV files are in the correct task directories with exact filenames

**Issue:** Plots not displaying
- **Solution:** Add `%matplotlib inline` in the first code cell of notebooks

**Issue:** Memory errors with large datasets
- **Solution:** Process data in chunks or reduce dataset size for testing

---

## Next Steps & Advanced Topics

### For Continued Learning:
- Time series analysis and forecasting
- NLP and text analytics
- Deep learning models (Neural Networks)
- Ensemble methods and stacking
- Production-ready model deployment
- Cloud-based analytics (AWS, GCP, Azure)

### Potential Project Extensions:
- Combine churn and loan prediction for customer lifetime value
- A/B testing framework for marketing campaigns
- Real-time risk scoring pipeline
- Dashboard creation with Tableau/Power BI
- Model deployment with Flask/FastAPI

---

## Contributing

This is an internship project. For improvements or corrections:
1. Document your changes clearly
2. Test all code before committing
3. Update this README if adding new tasks or features

---

## License

This project is created for educational purposes by DevelopersHub Corporation.

---

## Contact & Support

For questions or support regarding this internship program, please contact the Data Science team at DevelopersHub Corporation.

**Last Updated:** May 2024  
**Version:** 1.0  
**Status:** ✅ All 5 tasks completed and documented
