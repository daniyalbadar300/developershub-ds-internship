import json
from pathlib import Path

path = Path(r'C:\Users\saad\Desktop\developershub-ds-internship\Task2_Credit_Risk\task2_credit_risk.ipynb')
nb = json.loads(path.read_text(encoding='utf-8'))
source = r'''# ============================================================
# Task 2: Credit Risk Prediction
# DevelopersHub Corporation – Data Science & Analytics Internship
# ============================================================

# --- 1. Import Libraries ---
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# ============================================================
# 2. Load the Dataset
# ============================================================
# Use the available dataset file in this folder
df = pd.read_csv('test_Y3wMUE5_7gLdaTN.csv')

print('Shape:', df.shape)
print('\nFirst 5 rows:')
print(df.head())
print('\nColumn Info:')
print(df.info())
print('\nMissing Values:')
print(df.isnull().sum())

# ============================================================
# 3. Handle Missing Values
# ============================================================
# Fill categorical columns with mode (most frequent value)
cat_cols = ['Gender', 'Married', 'Dependents', 'Self_Employed', 'Credit_History', 'Loan_Amount_Term']
for col in cat_cols:
    if col in df.columns:
        df[col].fillna(df[col].mode()[0], inplace=True)

# Fill numerical columns with median (robust to outliers)
for col in ['LoanAmount', 'ApplicantIncome', 'CoapplicantIncome']:
    if col in df.columns:
        df[col].fillna(df[col].median(), inplace=True)

print('\nMissing Values After Cleaning:')
print(df.isnull().sum())

skip_model = 'Loan_Status' not in df.columns
if skip_model:
    print('\nLoan_Status column not found. Running descriptive analysis only.\n')

# ============================================================
# 4. Exploratory Data Analysis (EDA)
# ============================================================
if not skip_model:
    # --- 4a. Loan Status Distribution ---
    plt.figure(figsize=(5, 4))
    sns.countplot(data=df, x='Loan_Status', palette='Set2')
    plt.title('Loan Status Distribution (Y = Approved, N = Rejected)')
    plt.xlabel('Loan Status')
    plt.ylabel('Count')
    plt.tight_layout()
    plt.show()

    # --- 4b. Loan Amount Distribution ---
    plt.figure(figsize=(7, 4))
    sns.histplot(df['LoanAmount'], bins=30, kde=True, color='steelblue')
    plt.title('Loan Amount Distribution')
    plt.xlabel('Loan Amount (in thousands)')
    plt.ylabel('Frequency')
    plt.tight_layout()
    plt.show()

    # --- 4c. Loan Status by Education ---
    plt.figure(figsize=(6, 4))
    sns.countplot(data=df, x='Education', hue='Loan_Status', palette='Set1')
    plt.title('Loan Approval by Education Level')
    plt.xlabel('Education')
    plt.ylabel('Count')
    plt.tight_layout()
    plt.show()

    # --- 4d. Applicant Income vs Loan Amount ---
    plt.figure(figsize=(7, 5))
    sns.scatterplot(data=df, x='ApplicantIncome', y='LoanAmount',
                    hue='Loan_Status', palette='Set2', alpha=0.7)
    plt.title('Applicant Income vs Loan Amount')
    plt.xlabel('Applicant Income')
    plt.ylabel('Loan Amount')
    plt.tight_layout()
    plt.show()

    # --- 4e. Credit History vs Loan Status ---
    plt.figure(figsize=(5, 4))
    sns.countplot(data=df, x='Credit_History', hue='Loan_Status', palette='coolwarm')
    plt.title('Loan Status by Credit History')
    plt.xlabel('Credit History (1 = Good, 0 = Bad)')
    plt.ylabel('Count')
    plt.tight_layout()
    plt.show()
else:
    print('Available columns:', df.columns.tolist())
    print('\nData summary:')
    print(df.describe(include='all'))
    print('\nMissing values:')
    print(df.isnull().sum())

    if 'Credit_History' in df.columns:
        plt.figure(figsize=(6, 4))
        sns.countplot(data=df, x='Credit_History', palette='coolwarm')
        plt.title('Credit History Distribution')
        plt.xlabel('Credit History (1 = Good, 0 = Bad)')
        plt.ylabel('Count')
        plt.tight_layout()
        plt.show()

    if 'Education' in df.columns:
        plt.figure(figsize=(6, 4))
        sns.countplot(data=df, x='Education', palette='Set2')
        plt.title('Education Level Distribution')
        plt.xlabel('Education')
        plt.ylabel('Count')
        plt.tight_layout()
        plt.show()

    if 'LoanAmount' in df.columns:
        plt.figure(figsize=(7, 4))
        sns.histplot(df['LoanAmount'], bins=30, kde=True, color='steelblue')
        plt.title('Loan Amount Distribution')
        plt.xlabel('Loan Amount (in thousands)')
        plt.ylabel('Frequency')
        plt.tight_layout()
        plt.show()

    if 'ApplicantIncome' in df.columns and 'LoanAmount' in df.columns:
        plt.figure(figsize=(7, 5))
        sns.scatterplot(data=df, x='ApplicantIncome', y='LoanAmount', hue='Education' if 'Education' in df.columns else None, palette='Set2', alpha=0.7)
        plt.title('Applicant Income vs Loan Amount')
        plt.xlabel('Applicant Income')
        plt.ylabel('Loan Amount')
        plt.tight_layout()
        plt.show()

    print('\nNo Loan_Status target is available, so model training is skipped.')

# ============================================================
# 5. Encode Categorical Features
# ============================================================
if not skip_model:
    le = LabelEncoder()
    encode_cols = ['Gender', 'Married', 'Dependents', 'Education',
                   'Self_Employed', 'Property_Area', 'Loan_Status']

    for col in encode_cols:
        df[col] = le.fit_transform(df[col].astype(str))

    # ============================================================
    # 6. Prepare Features and Target
    # ============================================================
    X = df.drop(columns=['Loan_ID', 'Loan_Status'])
    y = df['Loan_Status']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    print(f"\nTraining samples: {X_train.shape[0]}, Testing samples: {X_test.shape[0]}")

    # ============================================================
    # 7. Train Models
    # ============================================================
    lr = LogisticRegression(max_iter=1000, random_state=42)
    lr.fit(X_train, y_train)
    lr_preds = lr.predict(X_test)

    dt = DecisionTreeClassifier(max_depth=5, random_state=42)
    dt.fit(X_train, y_train)
    dt_preds = dt.predict(X_test)

    # ============================================================
    # 8. Evaluate Models
    # ============================================================
    for name, preds in [("Logistic Regression", lr_preds), ("Decision Tree", dt_preds)]:
        print(f"\n{'='*40}")
        print(f"Model: {name}")
        print(f"Accuracy: {accuracy_score(y_test, preds):.4f}")
        print('Classification Report:')
        print(classification_report(y_test, preds))

        cm = confusion_matrix(y_test, preds)
        plt.figure(figsize=(5, 4))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=['Rejected', 'Approved'],
                    yticklabels=['Rejected', 'Approved'])
        plt.title(f'Confusion Matrix – {name}')
        plt.xlabel('Predicted')
        plt.ylabel('Actual')
        plt.tight_layout()
        plt.show()
else:
    print('\nSkipping model training and evaluation because Loan_Status is not available.')

# ============================================================
# 9. Conclusion
# ============================================================
# - Credit History is a key feature in the available dataset.
# - Education level is visible for customer segmentation.
# - Model training is skipped when the target label is unavailable.
print('\n✅ Task 2 analysis complete!')
'''
nb['cells'][0]['source'] = [line + '\n' for line in source.splitlines()]
path.write_text(json.dumps(nb, indent=1), encoding='utf-8')
print('notebook updated')
