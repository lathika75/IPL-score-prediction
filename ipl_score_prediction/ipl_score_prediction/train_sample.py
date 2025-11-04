import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

# Load dataset
df = pd.read_csv("sample_ipl_data.csv")

# Features and target
X = df[['batting_team', 'bowling_team', 'overs', 'runs', 'wickets',
        'runs_last_5', 'wickets_last_5']]
y = df['total']

# Convert categorical data to numbers
X = pd.get_dummies(X)

# Split"C:\Program Files\Python313\python.exe" -m pip install streamlit
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Save model
with open("ipl_score_model.pkl", "wb") as file:
    pickle.dump(model, file)

print("✅ Model trained and saved as ipl_score_model.pkl")

