import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier

print("🔹 Step 1: Loading dataset...")
data = pd.read_csv('telecom_churn.csv')
print(data)

print("🔹 Step 2: Encoding categorical columns...")
categorical_cols = data.select_dtypes(include=['object']).columns
label_encoders = {}
for col in categorical_cols:
    le = LabelEncoder()
    data[col] = le.fit_transform(data[col])
    label_encoders[col] = le
print("Encoded columns:", categorical_cols)

print("🔹 Step 3: Splitting features and target...")
X = data.drop('Churn', axis=1)
y = data['Churn']
print("X shape:", X.shape, "y shape:", y.shape)

print("🔹 Step 4: Scaling numeric data...")
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

print("🔹 Step 5: Training model...")
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

print("🔹 Step 6: Saving model...")
with open('model.pkl', 'wb') as f:
    pickle.dump({
        'model': model,
        'scaler': scaler,
        'label_encoders': label_encoders,
        'columns': X.columns.tolist()
    }, f)

print("✅ Model trained and saved as model.pkl")
