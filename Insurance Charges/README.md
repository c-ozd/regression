# An Analysis of Health Insurance Cost Prediction
---

## Introduction

This project predicts individual medical costs from health insurance providers using machine learning. The analysis covers the comprehensive workflow from data exploration and preprocessing to model training and evaluation. The study also uses **SHAP** (SHapley Additive exPlanations) for model interpretability.

## About Dataset

The analysis was conducted on the `insurance.csv` dataset, which comprises **1,338** observations and **7** distinct features. The dataset was determined to be *complete, with no missing values*.

* `age` $\longrightarrow$  Age of the person
* `sex` $\longrightarrow$ Gender of the person
* `bmi` $\longrightarrow$ Body Mass Index (BMI) of the person
* `children` $\longrightarrow$   The number of children covered by the health insurance plan
* `smoker` $\longrightarrow$  Smoking status of the person
* `region` $\longrightarrow$ Residential area of the person within US
* `charges` $\longrightarrow$ Medical costs billed by the health insurance provider *(target variable)*

## Methodology

The project starts with Exploratory Data Analysis (EDA) revealing that a significant right skew in the `charges` target variable. To prepare the data `log1p` transformation is applied to normalize the target variable, while a `ColumnTransformer` is used to handle the preprocessing of both numerical and categorical features

Several regression models (Linear Regression, Polynomial Regression, SVR, Random Forest, Gradient Boosting, XGBoost) are trained and evaluated. Hyperparameter tuning is conducted via `RandomizedSearchCV`.

Model performance is assessed with Mean Squared Error **(MSE)**, Root Mean Squared Error **(RMSE)**, Coefficient of Determination **($R^2$)**, and Mean Absolute Percentage Error **(MAPE)**

**SHAP** analysis is done in order to investigate and explain the relationships of features resulting in a particular prediction and to investigate the deviations from true values

## Results

Following the evaluation, the **XGBoost Regressor** was identified as the optimal model after hyperparameter tuning.

|Metric|Score|
|:-----|----:|
|MSE ($$^2$)|2.045 x $10^7$ |
|RMSE ($)|$ 4,522|
|$R^2$|0.8604|
|MAPE (%)|16.20|

## Future Work

Future work could involve:

* Modelling more *advanced* algorithms or ensemble techniques to improve accuracy further

* Developing separate models for *smokers* and *non-smokers* for niche predictions
---