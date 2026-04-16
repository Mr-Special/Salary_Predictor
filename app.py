import os
import pandas as pd
import numpy as np
from flask import Flask, request, jsonify, render_template
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

app = Flask(__name__)

model = None

def generate_mock_data(data_path):
    print("Generating 20,000 rows of expansive robust training data...")
    np.random.seed(42)
    n_samples = 20000
    
    country_base = {'USA': 50000, 'UK': 40000, 'Canada': 45000, 'Australia': 48000, 'India': 8000}
    countries = np.random.choice(['USA', 'UK', 'India', 'Canada', 'Australia'], n_samples)
    
    ages = np.random.uniform(21, 65, n_samples)
    experiences = np.maximum(0, ages - 22 - np.random.uniform(0, 5, n_samples))
    
    fields = np.random.choice(['Tech', 'Data', 'Design', 'Marketing', 'Sales'], n_samples)
    genders = np.random.choice(['Male', 'Female', 'Other'], n_samples, p=[0.48, 0.48, 0.04])
    
    educations = np.random.choice(['High School', "Bachelor's", "Master's", 'PhD'], n_samples, p=[0.3, 0.5, 0.15, 0.05])
    work_setups = np.random.choice(['Remote', 'Hybrid', 'On-site'], n_samples)
    
    salaries = []
    
    for i in range(n_samples):
        base = country_base[countries[i]]
        country_exp_value = {'USA': 4000, 'UK': 3000, 'Canada': 3500, 'Australia': 3800, 'India': 800}
        exp_addition = experiences[i] * country_exp_value[countries[i]]
        
        field_multipliers = {'Tech': 1.3, 'Data': 1.4, 'Design': 1.1, 'Marketing': 1.0, 'Sales': 1.15}
        gender_multipliers = {'Male': 1.0, 'Female': 0.96, 'Other': 0.98} 
        edu_multipliers = {'High School': 0.8, "Bachelor's": 1.0, "Master's": 1.2, 'PhD': 1.4}
        setup_multipliers = {'Remote': 0.95, 'Hybrid': 1.0, 'On-site': 1.05}
        
        salary = (base + exp_addition) * field_multipliers[fields[i]] * gender_multipliers[genders[i]] * edu_multipliers[educations[i]] * setup_multipliers[work_setups[i]]
        
        noise_scale = 5000 if countries[i] != 'India' else 1000
        salary += np.random.normal(0, noise_scale)
        salary = max(2000, salary) # Hard floor so nothing is negative
        salaries.append(salary)

    df = pd.DataFrame({
        'Age': np.round(ages, 1),
        'Experience': np.round(experiences, 1),
        'Field': fields,
        'Gender': genders,
        'Country': countries,
        'Education': educations,
        'Work_Setup': work_setups,
        'Salary': np.round(salaries, 2)
    })
    df.to_csv(data_path, index=False)
    print("Done generating 20,000 rows.")
    return df

def train_model():
    global model
    data_path = os.path.join(os.path.dirname(__file__), 'Salary_Data.csv')
    
    # Reload data if it's missing or has incorrect row count for this version
    try:
        df = pd.read_csv(data_path)
        if len(df) != 20000 or 'Education' not in df.columns:
            df = generate_mock_data(data_path)
    except:
        df = generate_mock_data(data_path)

    X = df[['Age', 'Experience', 'Field', 'Gender', 'Country', 'Education', 'Work_Setup']]
    y = df['Salary']

    categorical_features = ['Field', 'Gender', 'Country', 'Education', 'Work_Setup']
    categorical_transformer = OneHotEncoder(handle_unknown='ignore')

    preprocessor = ColumnTransformer(
        transformers=[
            ('cat', categorical_transformer, categorical_features)
        ],
        remainder='passthrough'
    )

    print("Training Random Forest Regressor on 20,000 rows...")
    model = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('regressor', RandomForestRegressor(n_estimators=50, random_state=42))
    ])

    model.fit(X, y)
    print("Model Trained.")

# Train the model upon loading the module
train_model()

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()
        age = float(data.get('age', 0))
        experience = float(data.get('experience', 0))
        field = data.get('field', 'Tech')
        gender = data.get('gender', 'Other')
        country = data.get('country', 'USA')
        education = data.get('education', "Bachelor's")
        work_setup = data.get('work_setup', 'Hybrid')
        
        input_data = pd.DataFrame([[age, experience, field, gender, country, education, work_setup]], 
                                  columns=['Age', 'Experience', 'Field', 'Gender', 'Country', 'Education', 'Work_Setup'])
        
        prediction = model.predict(input_data)[0]
        
        return jsonify({'success': True, 'predicted_salary': prediction})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

if __name__ == '__main__':
    app.run(debug=True, port=5000)
