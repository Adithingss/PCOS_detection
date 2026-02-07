from flask import Flask, request, jsonify, render_template
import pandas as pd
import numpy as np
import pickle
import json

# Load trained model and scaler
with open('rf_model.pkl', 'rb') as f:
    rf_model = pickle.load(f)
with open('scaler.pkl', 'rb') as f:
    scaler = pickle.load(f)

# Load dataset
df = pd.read_csv('CLEAN- PCOS SURVEY SPREADSHEET.csv')

# Initialize Flask app
app = Flask(__name__)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    input_data = np.array(data['data'])

    # Make prediction
    scaled_data = scaler.transform(input_data)
    prediction = rf_model.predict(scaled_data)

    # Unscaled input for recommendations
    unscaled_input = input_data[0]
    pcos_positive = int(prediction[0]) == 1
    recommendations = generate_lifestyle_recommendations(unscaled_input, pcos_positive)

    # Add new data to the dataset
    new_data = list(unscaled_input) + [int(prediction[0])]
    df.loc[len(df)] = new_data
    df.to_csv('CLEAN- PCOS SURVEY SPREADSHEET.csv', index=False)

    return jsonify({
        'prediction': int(prediction[0]),
        'recommendations': recommendations
    })

@app.route('/stats')
def stats():
    # Generate summary statistics (min-max only for normalization)
    desc = df.describe().T[['min', 'max']]
    stats_dict = desc.to_dict(orient='index')
    # Convert NumPy floats to Python floats for JSON serialization
    clean_stats = {
        feature: {k: float(v) for k, v in stat.items()}
        for feature, stat in stats_dict.items()
    }
    return jsonify(clean_stats)

def generate_lifestyle_recommendations(input_data, pcos_positive=False):
    # Generate recommendations based on the patient's data
    age, weight, height, _, cycle_irregularity, weight_gain, excess_hair, skin_darkening, hair_loss, acne, fast_food, exercise, mood_swings, periods_regular, period_duration = input_data
    bmi = weight / ((height / 100) ** 2)
    recs = []

    # General lifestyle recommendations
    if bmi >= 25:
        recs.append("Adopt a balanced diet to manage weight (BMI indicates overweight).")
    if fast_food:
        recs.append("Limit fast food intake to improve hormonal balance.")
    if not exercise:
        recs.append("Add regular physical activity like walking, yoga, or cycling.")
    if cycle_irregularity:
        recs.append("Track menstrual cycles and consider consulting a gynecologist.")
    if mood_swings:
        recs.append("Practice stress reduction techniques like meditation or therapy.")
    if weight_gain:
        recs.append("Monitor diet and consider speaking with a nutritionist.")
    if not periods_regular:
        recs.append("Irregular periods can indicate hormonal imbalance — follow up with a doctor.")
    
    # Additional recommendations for PCOS diagnosis
    if pcos_positive:
        recs.append("Since the model indicates possible PCOS, please consult a gynecologist for further diagnosis.")
        recs.append("Add regular physical activity like yoga or walking to manage PCOS symptoms.")
        recs.append("Limit processed foods and sugars to maintain a healthy weight and balance hormones.")
        recs.append("Monitor your menstrual cycle closely and keep track of any irregularities.")

    # Recommendations if no PCOS detected
    if not pcos_positive:
        recs.append("Maintain a balanced diet and exercise routine to keep hormonal health in check.")
    
    # If no recommendations generated, provide positive feedback
    if not recs:
        recs.append("Your lifestyle inputs look great! Keep up the healthy habits.")

    # General additional recommendations regardless of PCOS result
    additional_recommendations = [
        "If you have irregular periods, consider consulting a doctor for further evaluation.",
        "PCOS runs in families — your history suggests getting evaluated regularly.",
        "Consider fertility counseling if facing difficulties conceiving (if married and infertility history exists).",
        "Oligomenorrhoea can affect fertility — consult a healthcare provider for advice."
    ]

    # Combine lifestyle and additional recommendations
    recs.extend(additional_recommendations)

    return recs

if __name__ == "__main__":
    app.run(debug=True)
