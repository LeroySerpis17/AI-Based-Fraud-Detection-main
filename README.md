# AI-Based Fraud Detection

This project implements various machine learning techniques for credit card fraud detection using different data balancing methods.

## Setup Instructions

1. Install the required Python packages:

   ```bash
   pip install numpy pandas scikit-learn imblearn
   ```

2. Required Python packages:

   - imblearn (for data balancing)
   - numpy
   - pandas
   - scikit-learn

## Project Structure

- `BalanceDataset.py`: Contains different data balancing methods including:
  - Random Over Sampling
  - Random Under Sampling
  - SMOTE (Synthetic Minority Over-sampling Technique)
  - ADASYN (Adaptive Synthetic Sampling)

## How to Run

1. Make sure you have your credit card transaction dataset in CSV format
2. Import the balancing methods from `BalanceDataset.py`:

   ```python
   from BalanceDataset import (
       balancedWithRandomOverSampler,
       balancedWithRandomUnderSampler,
       balanceWithSMOTE,
       balanceWithADASYN
   )
   ```

3. Use any of the balancing methods with your training data:

   ```python
   # Example usage:
   X_train_balanced, y_train_balanced = balancedWithRandomOverSampler(X_train, y_train)
   # or
   X_train_balanced, y_train_balanced = balanceWithSMOTE(X_train, y_train)
   ```

Each balancing method will display the distribution of fraudulent vs non-fraudulent cases in the balanced dataset.

Note: Make sure your input data (`X_train`) contains the features and `y_train` contains the binary labels (0 for non-fraud, 1 for fraud).



