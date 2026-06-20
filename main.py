import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report, 
    confusion_matrix, 
    roc_auc_score, 
    roc_curve
)

# ==========================================
# STEP 1: Generate a Synthetic Dataset
# ==========================================
# We generate realistic financial data for 1000 individuals.
# Feel free to replace this section with `df = pd.read_csv('your_data.csv')` later.

np.random.seed(42)
n_samples = 1000

data = {
    'Income': np.random.normal(50000, 15000, n_samples).clip(min=10000),
    'Debt': np.random.normal(20000, 10000, n_samples).clip(min=0),
    'Payment_History_Score': np.random.randint(300, 850, n_samples), # Credit-score like
    'Credit_Utilization': np.random.uniform(0.1, 1.0, n_samples),
    'Num_Open_Accounts': np.random.randint(1, 15, n_samples)
}

df = pd.DataFrame(data)

# Create a realistic target variable 'Default' (1 = Default, 0 = Paid)
# People with high utilization, low payment history, and high debt are more likely to default.
risk_score = (
    (df['Credit_Utilization'] * 2) + 
    (df['Debt'] / df['Income']) - 
    (df['Payment_History_Score'] / 850)
)
# Convert continuous risk score into binary categories based on a threshold
df['Default'] = (risk_score > risk_score.median()).astype(int)

# ==========================================
# STEP 2: Feature Engineering
# ==========================================
# Creating new, highly predictive features from existing ones.

# Debt-to-Income (DTI) ratio is a massive indicator of creditworthiness
df['Debt_to_Income_Ratio'] = df['Debt'] / df['Income']

# Discretize payment history into risk categories
df['Is_Poor_Payment_History'] = (df['Payment_History_Score'] < 580).astype(int)

# ==========================================
# STEP 3: Data Preprocessing
# ==========================================
# Define our Features (X) and Target (y)
X = df.drop('Default', axis=1)
y = df['Default']

# Split the data into Training (80%) and Testing (20%) sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Standardize the features so variables with different scales (like Income vs. Utilization)
# don't bias the model.
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ==========================================
# STEP 4: Model Training
# ==========================================
# Using Random Forest as it handles non-linear relationships well and resists overfitting.
model = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)
model.fit(X_train_scaled, y_train)

# ==========================================
# STEP 5: Model Evaluation
# ==========================================
# Make predictions
y_pred = model.predict(X_test_scaled)
y_pred_proba = model.predict_proba(X_test_scaled)[:, 1] # Probabilities for ROC-AUC

# Print out the required metrics
print("--- CREDIT SCORING MODEL EVALUATION ---")
print("\n1. Classification Report (Precision, Recall, F1-Score):")
print(classification_report(y_test, y_pred))

print("\n2. Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

roc_auc = roc_auc_score(y_test, y_pred_proba)
print(f"\n3. ROC-AUC Score: {roc_auc:.4f}")

# ==========================================
# STEP 6: Feature Importance (Bonus for your internship presentation)
# ==========================================
feature_importances = pd.DataFrame(
    model.feature_importances_,
    index=X.columns,
    columns=['Importance']
).sort_values('Importance', ascending=False)

print("\n--- FEATURE IMPORTANCES ---")
print(feature_importances)