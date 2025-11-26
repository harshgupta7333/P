import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.impute import SimpleImputer

# Load dataset
data = pd.read_csv('housing.csv')

# Define features and target
X = data.drop(columns=['median_house_value', 'ocean_proximity'])
y = data['median_house_value']

# Step 1: Handle missing values by imputing with mean
imputer = SimpleImputer(strategy='mean')  # replace NaN with column mean
X_imputed = imputer.fit_transform(X)      # returns a NumPy array

# Step 2: Split dataset
X_train, X_test, y_train, y_test = train_test_split(X_imputed, y, test_size=0.2, random_state=42)

# Step 3: Train Linear Regression
model = LinearRegression()
model.fit(X_train, y_train)

# Step 4: Make predictions
y_pred = model.predict(X_test)

# Step 5: Compute errors
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)

print(f"Mean Absolute Error (MAE): {mae:.2f}")
print(f"Mean Squared Error (MSE): {mse:.2f}")
print(f"Root Mean Squared Error (RMSE): {rmse:.2f}")
