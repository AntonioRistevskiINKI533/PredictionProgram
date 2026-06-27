# Sample code for sales prediction using linear regression

# Import necessary libraries
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
import joblib

# Load your sales dataset
sales_data = pd.read_csv('train.csv')  # Replace 'train.csv' with your file path
sales_data = sales_data.drop(['store','item'], axis=1)
sales_data['date'] = pd.to_datetime(sales_data['date']) # , format='%Y%m%d'
sales_data['date'] = sales_data['date'].dt.to_period("M")

monthly_sales = sales_data.groupby('date').sum().reset_index()
monthly_sales['date'] = monthly_sales['date'].dt.to_timestamp()

sales_data = sales_data.groupby('date').sum().reset_index()
sales_data.set_index('date', drop=True, inplace=True)

# Data preprocessing and feature selection
# Assume 'feature_cols' contains the relevant features for prediction
feature_cols = ['sales']  # Replace with your features
X = sales_data[feature_cols]
y = sales_data['sales']  # Replace 'target_column' with your target variable

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.8, random_state=42)

# Initialize and train the linear regression model
model = LinearRegression()
model.fit(X_train, y_train)

# Make predictions
y_pred = model.predict(X_test)

sales_dates = monthly_sales['date'][-12:].reset_index(drop=True) # Само последните 12 месеци.
predict_df = pd.DataFrame(sales_dates)

#for i in range(0, predict_df.shape[0]):
#    predict_df['Date'][i] = predict_df['Date'][i] + relativedelta(months=predict_df.shape[0])

# Evaluate the model
mse = mean_squared_error(y_test, y_pred)
print(f"Mean Squared Error: {mse}")

print(predict_df.head(100))
#predict_df = predict_df.merge(y_pred, left_index=True, right_index=True)


import matplotlib.pyplot as plt

#plt.plot(monthly_sales)
plt.plot(y_pred)
plt.show()
print(y_pred)