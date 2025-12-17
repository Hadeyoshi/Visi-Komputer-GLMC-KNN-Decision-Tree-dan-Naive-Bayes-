from flask import Flask, render_template, request
from sklearn.naive_bayes import CategoricalNB
from sklearn.preprocessing import LabelEncoder

# ===============================
# MATPLOTLIB NON-GUI (WAJIB)
# ===============================
import matplotlib
matplotlib.use('Agg') 

import matplotlib.pyplot as plt

# ===============================
# MACHINE LEARNING
# ===============================
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.preprocessing import LabelEncoder
import pandas as pd
import numpy as np

# ===============================
# IMAGE & UTILITIES
# ===============================
from PIL import Image
import math
import os



app = Flask(__name__)

# ==========================
# MANUAL GLCM IMPLEMENTATION
# ==========================
def compute_glcm(img, angle=0, distance=1):
    gray = img.convert('L')
    pixels = np.array(gray, dtype=np.uint8)
    h, w = pixels.shape
    max_gray = 256
    glcm = np.zeros((max_gray, max_gray), dtype=int)

    if angle == 0:
        dr, dc = 0, distance
    elif angle == 45:
        dr, dc = -distance, distance
    elif angle == 90:
        dr, dc = -distance, 0
    elif angle == 135:
        dr, dc = -distance, -distance
    else:
        raise ValueError("Sudut harus 0, 45, 90, atau 135")

    for i in range(h):
        for j in range(w):
            r2, c2 = i + dr, j + dc
            if 0 <= r2 < h and 0 <= c2 < w:
                p1, p2 = int(pixels[i, j]), int(pixels[r2, c2])
                glcm[p1, p2] += 1

    glcm = glcm + glcm.T
    glcm = glcm / np.sum(glcm)
    return glcm

def glcm_features(glcm):
    contrast = np.sum([[(i-j)**2 * glcm[i,j] for j in range(glcm.shape[1])] for i in range(glcm.shape[0])])
    energy = np.sum(glcm**2)
    homogeneity = np.sum([[glcm[i,j]/(1+abs(i-j)) for j in range(glcm.shape[1])] for i in range(glcm.shape[0])])
    entropy = -np.sum(glcm*np.log(glcm + 1e-10))
    return contrast, energy, homogeneity, entropy


@app.route('/glcm', methods=['GET', 'POST'])
def glcm_page():
    result = None
    image_url = None
    if request.method == 'POST':
        file = request.files['image']
        angle = int(request.form['angle'])
        if file:
            path = os.path.join('static', file.filename)
            img = Image.open(file.stream).convert('RGB')
            img.save(path)

            glcm = compute_glcm(img, angle)
            contrast, energy, homogeneity, entropy = glcm_features(glcm)
            result = {
                'Kontras': round(contrast, 4),
                'Energi': round(energy, 4),
                'Homogenitas': round(homogeneity, 4),
                'Entropi': round(entropy, 4)
            }
            image_url = path
    return render_template('glcm.html', result=result, image_url=image_url)


# ==========================
# MANUAL KNN IRJET DATASET
# ==========================
dataset_bunga = [
    [5.1, 3.5, 1.4, 0.2, "Setosa"],
    [4.9, 3.0, 1.4, 0.2, "Setosa"],
    [6.2, 2.8, 4.8, 1.8, "Virginica"],
    [5.9, 3.0, 5.1, 1.8, "Virginica"],
    [5.7, 2.8, 4.1, 1.3, "Versicolor"],
    [6.0, 2.9, 4.5, 1.5, "Versicolor"],
]

def euclidean_distance(a, b):
    return math.sqrt(sum((x - y)**2 for x, y in zip(a, b)))

def knn_predict(data, test_point, k):
    distances = [(euclidean_distance(row[:4], test_point), row[4]) for row in data]
    distances.sort(key=lambda x: x[0])
    neighbors = [label for _, label in distances[:k]]
    return max(set(neighbors), key=neighbors.count)


@app.route('/knn', methods=['GET', 'POST'])
def knn_page():
    result = None
    data = None

    if request.method == 'POST':
        sepal_length = float(request.form['sepal_length'])
        sepal_width = float(request.form['sepal_width'])
        petal_length = float(request.form['petal_length'])
        petal_width = float(request.form['petal_width'])
        k = int(request.form['k'])

        test_point = [sepal_length, sepal_width, petal_length, petal_width]
        result = knn_predict(dataset_bunga, test_point, k)

        data = {
            'sepal_length': sepal_length,
            'sepal_width': sepal_width,
            'petal_length': petal_length,
            'petal_width': petal_width,
            'k': k
        }

    return render_template('knn.html', result=result, data=data)

# ==========================
# DECISION TREE - PLAY GOLF
# ==========================
@app.route('/decision-tree', methods=['GET', 'POST'])
def decision_tree_page():

    image_path = "static/decision_tree.png"
    os.makedirs("static", exist_ok=True)

    # ======================
    # DATASET
    # ======================
    data = {
        'Outlook': ['Sunny','Sunny','Overcast','Rainy','Rainy','Rainy','Overcast',
                    'Sunny','Sunny','Rainy','Sunny','Overcast','Overcast','Rainy'],
        'Temperature': ['Hot','Hot','Hot','Mild','Cool','Cool','Cool',
                        'Mild','Cool','Mild','Mild','Mild','Hot','Mild'],
        'Humidity': ['High','High','High','High','Normal','Normal','Normal',
                     'High','Normal','Normal','Normal','High','Normal','High'],
        'Windy': ['False','False','True','False','False','True','True',
                  'False','False','False','True','True','False','True'],
        'PlayGolf': ['No','No','Yes','Yes','Yes','No','Yes',
                     'No','Yes','Yes','Yes','Yes','Yes','No']
    }

    df = pd.DataFrame(data)

    # ======================
    # ENCODER PER KOLOM
    # ======================
    encoders = {}
    df_enc = df.copy()

    for col in df.columns:
        encoders[col] = LabelEncoder()
        df_enc[col] = encoders[col].fit_transform(df[col])

    X = df_enc.drop('PlayGolf', axis=1)
    y = df_enc['PlayGolf']

    # ======================
    # TRAIN MODEL
    # ======================
    model = DecisionTreeClassifier(criterion='entropy')
    model.fit(X, y)

    # ======================
    # VISUAL TREE
    # ======================
    plt.figure(figsize=(14, 7))
    plot_tree(
        model,
        feature_names=X.columns,
        class_names=['No','Yes'],
        filled=True
    )
    plt.savefig(image_path, bbox_inches='tight')
    plt.close()

    # ======================
    # PREDIKSI USER
    # ======================
    prediction = None
    input_data = None

    if request.method == 'POST':
        input_data = {
            'Outlook': request.form['Outlook'],
            'Temperature': request.form['Temperature'],
            'Humidity': request.form['Humidity'],
            'Windy': request.form['Windy']
        }

        encoded_input = [
            encoders[col].transform([input_data[col]])[0]
            for col in X.columns
        ]

        pred = model.predict([encoded_input])[0]
        prediction = "Yes (Main Golf)" if pred == 1 else "No (Tidak Main Golf)"

    return render_template(
    'decision_tree.html',
    prediction=prediction,
    user_input=input_data,
    tables=df.to_dict(orient='records'),
    tree_image="decision_tree.png"
    )

# ==========================
# NAIVE BAYES - PROMO BELANJA
# ==========================

@app.route('/naive-bayes', methods=['GET', 'POST'])
def naive_bayes_page():
    prediction = None
    posterior_manual = None
    input_data = None

    # ======================
    # DATASET
    # ======================
    data = {
        'Penghasilan': ['Tinggi','Sedang','Rendah','Tinggi','Sedang','Rendah','Tinggi','Sedang','Rendah','Tinggi'],
        'Pekerjaan': ['PNS','Swasta','Mahasiswa','Swasta','PNS','PNS','Mahasiswa','Swasta','Swasta','Swasta'],
        'Promo': ['Ada','Tidak','Ada','Ada','Tidak','Ada','Tidak','Ada','Tidak','Ada'],
        'Bel!': ['Ya','Tidak','Ya','Ya','Tidak','Ya','Tidak','Ya','Tidak','Ya']
    }

    df = pd.DataFrame(data)

    # ======================
    # MANUAL NAIVE BAYES
    # ======================
    def naive_bayes_manual(df, test):
        kelas = df['Bel!'].unique()
        prior = {}
        likelihood = {k: 1 for k in kelas}

        for k in kelas:
            prior[k] = len(df[df['Bel!'] == k]) / len(df)

        for feature in test:
            for k in kelas:
                subset = df[df['Bel!'] == k]
                count = len(subset[subset[feature] == test[feature]])
                likelihood[k] *= (count + 1) / (len(subset) + df[feature].nunique())

        posterior = {k: prior[k] * likelihood[k] for k in kelas}
        total = sum(posterior.values())
        for k in posterior:
            posterior[k] /= total

        return posterior

    # ======================
    # SKLEARN NAIVE BAYES
    # ======================
    encoders = {}
    df_encoded = df.copy()

    for col in df.columns:
        le = LabelEncoder()
        df_encoded[col] = le.fit_transform(df[col])
        encoders[col] = le

    X = df_encoded[['Penghasilan','Pekerjaan','Promo']]
    y = df_encoded['Bel!']

    model = CategoricalNB()
    model.fit(X, y)

    # ======================
    # HANDLE INPUT USER
    # ======================
    if request.method == 'POST':
        input_data = {
            'Penghasilan': request.form['Penghasilan'],
            'Pekerjaan': request.form['Pekerjaan'],
            'Promo': request.form['Promo']
        }

        posterior_manual = naive_bayes_manual(df, input_data)

        encoded_input = [
            encoders['Penghasilan'].transform([input_data['Penghasilan']])[0],
            encoders['Pekerjaan'].transform([input_data['Pekerjaan']])[0],
            encoders['Promo'].transform([input_data['Promo']])[0]
        ]

        pred = model.predict([encoded_input])[0]
        prediction = encoders['Bel!'].inverse_transform([pred])[0]

    return render_template(
        'naive_bayes.html',
        tables=df.to_dict(orient='records'),
        prediction=prediction,
        posterior=posterior_manual,
        user_input=input_data
    )

@app.route('/')
def home():
    return render_template('index.html')


if __name__ == "__main__":
    app.run(debug=True)
