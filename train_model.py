import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
import pickle

# Load dataset
data = pd.read_csv("sales_data.csv")

# Features
X = data[['price','discount']]

# Target
y = data['sales']

# Split data
X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.2)

# Train model
model = LinearRegression()
model.fit(X_train,y_train)

# Save model
pickle.dump(model, open("sales_model.pkl","wb"))

print("Model trained and saved!")