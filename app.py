from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)

# Load your trained model
import joblib
model = joblib.load('vaccine_model.pkl')

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get input from form
        features = [float(x) for x in request.form.values()]
        input_data = np.array([features])  # Convert to 2D array

        # Make prediction
        prediction = model.predict(input_data)

        result = "Yes" if prediction[0] == 0 else "No"
        # Display result
        return render_template('index.html', prediction_text=f'Predicted Output: {result}')

    except Exception as e:
        return render_template('index.html', prediction_text=f'Error: {str(e)}')

if __name__ == "__main__":
    app.run(debug=True)
