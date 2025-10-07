from flask import Flask, render_template, request, jsonify
import numpy as np
import pickle
import os

app = Flask(__name__)

# Load the trained model
MODEL_PATH = 'house_price_model.pkl'

def load_model():
    """Load the trained model from pickle file"""
    if os.path.exists(MODEL_PATH):
        with open(MODEL_PATH, 'rb') as f:
            model_package = pickle.load(f)
        return model_package
    else:
        return None

# Load model at startup
model_package = load_model()

if model_package:
    model = model_package['model']
    scaler = model_package['scaler']
    feature_names = model_package['feature_names']
    metrics = model_package['metrics']
    print("[OK] Model loaded successfully!")
else:
    print("[ERROR] Model not found. Please run setup_and_train.py first.")
    model = None
    scaler = None

@app.route('/')
def home():
    """Render the home page"""
    return render_template('index.html', metrics=metrics if model_package else None)

@app.route('/predict', methods=['POST'])
def predict():
    """Handle prediction requests"""
    try:
        if not model:
            return jsonify({
                'error': 'Model not loaded. Please train the model first.'
            }), 500
        
        # Get form data
        square_feet = float(request.form['square_feet'])
        bedrooms = int(request.form['bedrooms'])
        bathrooms = int(request.form['bathrooms'])
        age = int(request.form['age'])
        garage_spaces = int(request.form['garage_spaces'])
        distance_to_city = float(request.form['distance_to_city'])
        
        # Create feature array
        features = np.array([[square_feet, bedrooms, bathrooms, age, garage_spaces, distance_to_city]])
        
        # Scale features
        features_scaled = scaler.transform(features)
        
        # Make prediction
        prediction = model.predict(features_scaled)[0]
        
        # Return result
        return render_template('result.html', 
                             prediction=prediction,
                             square_feet=square_feet,
                             bedrooms=bedrooms,
                             bathrooms=bathrooms,
                             age=age,
                             garage_spaces=garage_spaces,
                             distance_to_city=distance_to_city)
    
    except Exception as e:
        return jsonify({'error': str(e)}), 400

@app.route('/api/predict', methods=['POST'])
def api_predict():
    """API endpoint for predictions (JSON)"""
    try:
        if not model:
            return jsonify({
                'error': 'Model not loaded. Please train the model first.'
            }), 500
        
        # Get JSON data
        data = request.get_json()
        
        # Extract features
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
        return jsonify({'error': str(e)}), 400

@app.route('/about')
def about():
    """Render the about page"""
    return render_template('about.html', metrics=metrics if model_package else None)

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)