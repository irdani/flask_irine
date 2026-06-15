from flask import Flask, render_template, request
import pickle
import pandas as pd

app = Flask(__name__)

# Load model dan scaler yang sudah dibuat tadi
models = pickle.load(open('model.pkl', 'rb'))
scaler = pickle.load(open('scaler.pkl', 'rb'))
model_names = list(models.keys())

# Halaman Utama
@app.route('/')
def index():
    return render_template('index.html', model_names=model_names)

# Proses Prediksi saat tombol ditekan
@app.route('/predict', methods=['POST'])
def predict():
    # Ambil data ketikan user dari form HTML
    data = {
        'Pregnancies': int(request.form['pregnancies']),
        'Glucose': int(request.form['glucose']),
        'BloodPressure': int(request.form['bloodpressure']),
        'SkinThickness': int(request.form['skinthickness']),
        'Insulin': int(request.form['insulin']),
        'BMI': float(request.form['bmi']),
        'DiabetesPedigreeFunction': float(request.form['dpf']),
        'Age': int(request.form['age'])
    }
    
    # Ubah format data agar bisa dibaca model
    df = pd.DataFrame([data])
    df_scaled = scaler.transform(df)
    
    # Pilih model dan lakukan prediksi
    selected_model = request.form['model']
    model = models[selected_model]
    pred = model.predict(df_scaled)[0]
    
    # Tentukan hasil teksnya
    prediction_text = "Diabetic" if pred == 1 else "Non-Diabetic"
    
    return render_template('index.html', prediction=prediction_text, model_names=model_names)

if __name__ == '__main__':
    app.run(debug=True)