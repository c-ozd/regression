# House Price Prediction
---

## Introduction

This project predicts house prices in Ames, Iowa, using a diverse set of features representing the property characteristics and neighborhood attributes. Project covers the full pipeline: data exploration, preprocessing, model training, and evaluation.

## Dataset

The dataset comes from the [Kaggle House Prices competition](https://www.kaggle.com/c/house-prices-advanced-regression-techniques/data), containing **1,460 training examples** and **81 features** describing residential homes.  
Features include property size, location, condition, overall quality, etc...

## Methodology

1. **Exploratory Data Analysis (EDA):**
   - Identified heavily skewed numerical variables.
   - Visualized distributions, correlations, and missing values.
   - Detected categorical variables requiring encoding (ordinal vs nominal).

2. **Data Preprocessing:**
   - Built a preprocessing pipeline using `Pipeline` and `ColumnTransformer`.
   - Applied (Depending on Model Requirements):
     - Log transformation (`np.log1p`) for skewed numerical features.
     - Scaling for numerical variables.
     - Ordinal encoding for ordered categorical features.
     - One-hot encoding for nominal categorical features.
     - Custom Imputation for a continuous numerical feature

3. **Model Training & Evaluation:**
   - 5-Fold Cross Validation is used as the train size is low to use holdout cross validation
   - Models evaluated with **Root Mean Squared Error (RMSE)** during training.
   - Kaggle leaderboard scores evaluated with **Root Mean Squared Log Error (RMSLE)**.

**Models Trained and Evaluated**

* Linear Regression
* Ridge Regression
* Lasso Regression
* Support Vector Regression (SVR)
* Random Forest Regressor
* Gradient Boosting Regressor
* XGBoost Regressor
* CatBoost Regressor

## Results

I've trained single model, and the best performing model (XGBoost) achieved **RMSLE** of **0.12385** on the test set (*vs 0.122271 on train set*)

## Notes for Future Work

* **Feature Engineering:** More advanced feature engineering could be performed to create new, more informative features. (Maybe adding interaction)
* **Ensemble Methods:** Stacking or Voting regressors could be used to combine the predictions of multiple models and potentially improve performance.
* **Deeper Hyperparameter Tuning:** A more exhaustive hyperparameter search could be conducted to further optimize the model.
* **Domain Knowledge**