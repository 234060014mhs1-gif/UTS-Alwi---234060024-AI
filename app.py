from flask import Flask, render_template, request
import joblib
import numpy as np

app = Flask(__name__)

# 1. Load Model dan Encoder
try:
    model = joblib.load('model_mobil_bekas.joblib')
    encoder = joblib.load('encoder_mobil.joblib')
    print("--- Model & Encoder Berhasil Dimuat! ---")
except Exception as e:
    print(f"--- ERROR: Filenya belum ada di folder! {e} ---")

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if request.method == 'POST':
        try:
            # 2. Ambil data dari Form HTML
            year = int(request.form['year'])
            km_driven = int(request.form['km_driven'])
            mileage = float(request.form['mileage'])
            engine = float(request.form['engine'])
            max_power = float(request.form['max_power'])
            seats = float(request.form['seats'])

            # 3. Transformasi data kategori pake Encoder
            fuel = encoder.transform([request.form['fuel']])[0]
            seller_type = encoder.transform([request.form['seller_type']])[0]
            transmission = encoder.transform([request.form['transmission']])[0]
            owner = encoder.transform([request.form['owner']])[0]

            # 4. Susun data jadi array
            # Menambahkan satu angka 0 di akhir supaya totalnya jadi 11 fitur
            input_data = np.array([[year, km_driven, fuel, seller_type, 
                                    transmission, owner, mileage, engine, 
                                    max_power, seats, 0]]) 
            
            # 5. Eksekusi Prediksi
            prediction = model.predict(input_data)[0]
            
            # Format angka biar ada koma ribuan
            formatted_result = "{:,.2f}".format(prediction)

            return render_template('index.html', prediction_text=f'Estimasi Harga Mobil: {formatted_result}')
        
        except Exception as e:
            return render_template('index.html', prediction_text=f'Waduh Error Bestie: {str(e)}')

if __name__ == "__main__":
    print("--- Server Jalan di http://127.0.0.1:5000 ---")
    app.run(host='127.0.0.1', port=5000, debug=True)