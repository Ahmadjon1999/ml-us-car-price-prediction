# US Used Car Price Prediction (Regression)

Predicting the market price of used cars in the US from their characteristics: brand, model, year, mileage, title status, color, location and auction condition.

**Data:** 2,499 car listings from the US market (`price` in USD as the target).

## Approach

1. **Exploration**: distributions of numeric features and their correlation with price
2. **Train/test split**: 80% / 20%
3. **Preprocessing** with scikit-learn `Pipeline` + `ColumnTransformer`
   - numeric features (year, mileage, lot): `StandardScaler`
   - categorical features (brand, model, title status, color, state, country, condition and others): `OneHotEncoder`
4. **Models compared**: Linear Regression, Decision Tree, Random Forest
5. **Evaluation**: RMSE, MAE and R² on the hold-out test set

## Results (20% test set)

| Model | RMSE ↓ | MAE ↓ | R² ↑ |
|---|---|---|---|
| Decision Tree | $7,828 | $4,739 | 0.613 |
| Linear Regression | $6,771 | $4,534 | 0.711 |
| **Random Forest** | **$6,590** | **$4,059** | **0.726** |

The Random Forest model predicts car prices with an average error of about **$4,100** and explains about **73%** of the price variance.

## Tech Stack

Python · pandas · NumPy · scikit-learn (Pipeline, ColumnTransformer, LinearRegression, DecisionTreeRegressor, RandomForestRegressor) · Matplotlib · Seaborn · Google Colab

## How to run

Open `us_car_price_prediction.ipynb` in Google Colab or Jupyter and run all cells. The dataset is loaded directly from a URL.
