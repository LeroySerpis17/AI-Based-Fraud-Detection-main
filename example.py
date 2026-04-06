import pandas as pd
from sklearn.model_selection import train_test_split
from BalanceDataset import (
    balancedWithRandomOverSampler,
    balancedWithRandomUnderSampler,
    balanceWithSMOTE,
    balanceWithADASYN
)

# Load your dataset
# Replace 'your_dataset.csv' with your actual dataset file
df = pd.read_csv('your_dataset.csv')

# Prepare your features (X) and target variable (y)
# Adjust these columns based on your dataset
X = df.drop('fraud_label', axis=1)  # Replace 'fraud_label' with your target column name
y = df['fraud_label']

# Split the data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Try different balancing methods
print("\nUsing Random Over Sampler:")
X_train_ros, y_train_ros = balancedWithRandomOverSampler(X_train, y_train)

print("\nUsing Random Under Sampler:")
X_train_rus, y_train_rus = balancedWithRandomUnderSampler(X_train, y_train)

print("\nUsing SMOTE:")
X_train_smote, y_train_smote = balanceWithSMOTE(X_train, y_train)

print("\nUsing ADASYN:")
X_train_adasyn, y_train_adasyn = balanceWithADASYN(X_train, y_train)