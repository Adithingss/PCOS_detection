import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import pickle

# Load dataset
data = pd.read_csv('CLEAN- PCOS SURVEY SPREADSHEET.csv')
data.columns = [
    "Age", "Weight", "Height", "Blood_Group", "Cycle_Regularity", 
    "Weight_Gain", "Excess_Hair", "Skin_Darkening", "Hair_Loss",
    "Acne", "Fast_Food", "Exercise", "PCOS_Diagnosis", 
    "Mood_Swings", "Periods_Regular", "Period_Duration"
]

# Split into features and label
X = data.drop("PCOS_Diagnosis", axis=1)
y = data["PCOS_Diagnosis"]

# Standardize features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

# Train the model
rf_model = RandomForestClassifier(random_state=42)
rf_model.fit(X_train, y_train)

# Save model and scaler
with open('rf_model.pkl', 'wb') as f:
    pickle.dump(rf_model, f)

with open('scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)

print("Model and Scaler saved.")
