import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from xgboost import XGBRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, LSTM
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

store_sales = pd.read_csv("train.csv")
store_sales.head(10)
print(store_sales.head(10))

# Check for null values in the dataset
### Во count важно е да пишува non-null, ако така пишува тогаш е вод ред.

store_sales.info()

# Dropping store and item columns

store_sales = store_sales.drop(['store','item'], axis=1)
store_sales.info()

# Converting date from object datatype to dateTime datatype

store_sales['date'] = pd.to_datetime(store_sales['date'])
store_sales.info()

# Converting date to a Month period, and then sum the number of items in each month

store_sales['date'] = store_sales['date'].dt.to.period("M")
monthly_sales = store_sales.groupby('date').sum().reset_index()

# Convert the resulting date column to tiemstamp datetype