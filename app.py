from flask import Flask, render_template, request
import joblib
import numpy as np

app = Flask(__name__)
model = joblib.load('knn_model.pkl')

@app.route('/', methods=['GET', 'POST'])
def index():
    prediction = None
    if request.method == 'POST':
        try:
            features = [
                float(request.form['feature1']),
                float(request.form['feature2']),
                float(request.form['feature3']),
                float(request.form['feature4'])
            ]
            prediction = model.predict([features])[0]
        except:
            prediction = "Invalid input"
    return render_template('index.html', prediction=prediction)

if __name__ == '__main__':
    app.run(debug=True)
