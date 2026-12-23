import pandas as pd
from sklearn.linear_model import LinearRegression

# Create sample dataset
data = {
    'Hours': [2, 3, 4, 5, 6],
    'Marks': [40, 50, 60, 70, 80]
}

df = pd.DataFrame(data)

# Prepare data
X = df[['Hours']]
y = df['Marks']

# Train model
model = LinearRegression()
model.fit(X, y)

# Predict marks
prediction = model.predict([[7]])

print("Predicted Marks:", prediction[0])
