import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import pickle
import os

print("="*70)
print(" COMPLETE SETUP: DATASET GENERATION + MODEL TRAINING")
print("="*70)

# STEP 1: Clean up old files
print("\n[1/4] Cleaning up old files...")
if os.path.exists('house_data.csv'):
    os.remove('house_data.csv')
    print("  [OK] Removed old house_data.csv")
if os.path.exists('house_price_model.pkl'):
    os.remove('house_price_model.pkl')
    print("  [OK] Removed old house_price_model.pkl")

# STEP 2: Generate Dataset
print("\n[2/4] Generating dataset...")
np.random.seed(42)
n_samples = 1000

square_feet = np.random.randint(800, 4000, n_samples)
bedrooms = np.random.randint(1, 6, n_samples)
bathrooms = np.random.randint(1, 4, n_samples)
age = np.random.randint(0, 50, n_samples)
garage_spaces = np.random.randint(0, 3, n_samples)
distance_to_city = np.random.uniform(0, 50, n_samples)

price = (
    150 * square_feet +
    20000 * bedrooms +
    15000 * bathrooms +
    -500 * age +
    10000 * garage_spaces +
    -1000 * distance_to_city +
    np.random.normal(0, 30000, n_samples)
)

df = pd.DataFrame({
    'square_feet': square_feet,
    'bedrooms': bedrooms,
    'bathrooms': bathrooms,
    'age': age,
    'garage_spaces': garage_spaces,
    'distance_to_city': distance_to_city,
    'price': price
})

df.to_csv('house_data.csv', index=False, encoding='utf-8')
print(f"  [OK] Dataset created with {len(df)} records")
print(f"  [OK] Saved to 'house_data.csv' ({os.path.getsize('house_data.csv'):,} bytes)")

# STEP 3: Train Model
print("\n[3/4] Training machine learning model...")

X = df.drop('price', axis=1)
y = df['price']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(f"  -> Training samples: {len(X_train)}")
print(f"  -> Testing samples: {len(X_test)}")

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

model = RandomForestRegressor(
    n_estimators=100,
    max_depth=15,
    min_samples_split=5,
    random_state=42,
    n_jobs=-1
)

model.fit(X_train_scaled, y_train)
print("  [OK] Model training completed")

y_pred_test = model.predict(X_test_scaled)

test_r2 = r2_score(y_test, y_pred_test)
test_rmse = np.sqrt(mean_squared_error(y_test, y_pred_test))
test_mae = mean_absolute_error(y_test, y_pred_test)

print(f"\n  Model Performance:")
print(f"     R2 Score: {test_r2:.4f}")
print(f"     RMSE: ${test_rmse:,.2f}")
print(f"     MAE: ${test_mae:,.2f}")

# STEP 4: Save Model
print("\n[4/4] Saving model...")

model_package = {
    'model': model,
    'scaler': scaler,
    'feature_names': list(X.columns),
    'metrics': {
        'test_r2': float(test_r2),
        'test_rmse': float(test_rmse),
        'test_mae': float(test_mae)
    }
}

with open('house_price_model.pkl', 'wb') as f:
    pickle.dump(model_package, f, protocol=pickle.HIGHEST_PROTOCOL)

file_size = os.path.getsize('house_price_model.pkl')
print(f"  [OK] Model saved to 'house_price_model.pkl' ({file_size:,} bytes)")

# Verify
with open('house_price_model.pkl', 'rb') as f:
    test_load = pickle.load(f)
print("  [OK] Model verified - loads successfully")

# Test prediction
sample = np.array([[2500, 3, 2, 10, 2, 15]])
sample_scaled = scaler.transform(sample)
prediction = model.predict(sample_scaled)[0]

print(f"\n  Test Prediction:")
print(f"     House: 2500 sq ft, 3 bed, 2 bath, 10 yrs, 2 garage, 15 km")
print(f"     Predicted Price: ${prediction:,.2f}")

print("\n" + "="*70)
print("SUCCESS! Everything is ready.")
print("="*70)
print("\nNext step: Run the Flask app")
print("   Command: python app.py")
print("\n   Then open: http://127.0.0.1:5000")
print("="*70)