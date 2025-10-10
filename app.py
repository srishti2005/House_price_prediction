from flask import Flask, render_template, request, jsonify
import numpy as np
import pickle
import os
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
import pandas as pd
from sklearn.model_selection import train_test_split

app = Flask(__name__)

# Model initialization
MODEL_PATH = 'house_price_model.pkl'

def create_and_train_model():
    """Create dataset and train model if not exists"""
    print("Creating and training model...")
    
    # Generate synthetic dataset
    np.random.seed(42)
    n_samples = 1000
    
    square_feet = np.random.randint(800, 4000, n_samples)
    bedrooms = np.random.randint(1, 6, n_samples)
    bathrooms = np.random.randint(1, 4, n_samples)
    age = np.random.randint(0, 50, n_samples)
    garage_spaces = np.random.randint(0, 3, n_samples)
    distance_to_city = np.random.uniform(0, 50, n_samples)
    
    # Price calculation with realistic relationships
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
    
    # Prepare features and target
    X = df.drop('price', axis=1)
    y = df['price']
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Train model
    model = RandomForestRegressor(
        n_estimators=100,
        max_depth=15,
        min_samples_split=5,
        random_state=42,
        n_jobs=-1
    )
    
    model.fit(X_train_scaled, y_train)
    
    # Calculate metrics
    from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
    
    y_pred = model.predict(X_test_scaled)
    test_r2 = r2_score(y_test, y_pred)
    test_rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    test_mae = mean_absolute_error(y_test, y_pred)
    
    # Save model package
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
    
    with open(MODEL_PATH, 'wb') as f:
        pickle.dump(model_package, f)
    
    print(f"Model trained successfully!")
    print(f"R² Score: {test_r2:.4f}")
    print(f"RMSE: ${test_rmse:,.2f}")
    print(f"MAE: ${test_mae:,.2f}")
    
    return model_package

def load_model():
    """Load the trained model from pickle file"""
    if os.path.exists(MODEL_PATH):
        with open(MODEL_PATH, 'rb') as f:
            return pickle.load(f)
    else:
        return create_and_train_model()

# Load or create model at startup
model_package = load_model()
model = model_package['model']
scaler = model_package['scaler']
feature_names = model_package['feature_names']
metrics = model_package['metrics']

print("\n" + "="*60)
print("✓ Model loaded successfully!")
print(f"✓ R² Score: {metrics['test_r2']:.4f}")
print(f"✓ RMSE: ${metrics['test_rmse']:,.2f}")
print(f"✓ MAE: ${metrics['test_mae']:,.2f}")
print("="*60 + "\n")

@app.route('/')
def home():
    """Render the main page"""
    return render_template('index.html')

@app.route('/api/predict', methods=['POST'])
def predict():
    """API endpoint for predictions"""
    try:
        # Get data from JSON request
        data = request.get_json()
        
        square_feet = float(data['square_feet'])
        bedrooms = int(data['bedrooms'])
        bathrooms = int(data['bathrooms'])
        age = int(data['age'])
        garage_spaces = int(data['garage_spaces'])
        distance_to_city = float(data['distance_to_city'])
        
        # Create feature array
        features = np.array([[square_feet, bedrooms, bathrooms, age, garage_spaces, distance_to_city]])
        
        # Scale features
        features_scaled = scaler.transform(features)
        
        # Make prediction
        prediction = model.predict(features_scaled)[0]
        
        return jsonify({
            'success': True,
            'predicted_price': float(prediction),
            'input_features': {
                'square_feet': square_feet,
                'bedrooms': bedrooms,
                'bathrooms': bathrooms,
                'age': age,
                'garage_spaces': garage_spaces,
                'distance_to_city': distance_to_city
            }
        })
    
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 400

@app.route('/api/metrics')
def get_metrics():
    """API endpoint to get model metrics"""
    return jsonify({
        'success': True,
        'metrics': metrics
    })

if __name__ == '__main__':
    print("\n🚀 Starting Flask server...")
    print("📍 Open your browser and go to: http://127.0.0.1:5000")
    print("Press CTRL+C to quit\n")
    app.run(debug=True, host='0.0.0.0', port=5000)