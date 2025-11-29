import numpy as np
import cv2
from flask import Flask, request, jsonify
from flask_cors import CORS
from tensorflow.keras.models import load_model

app = Flask(__name__)
CORS(app)

MODELO_PATH = 'modelo.h5'
IMG_SIZE = 250 # Mismo tamaño que en el notebook

print("Cargando modelo...")
try:
    modelo = load_model(MODELO_PATH)
    print("¡Listo!")
except Exception as e:
    print(f"Error: {e}")

def procesar_imagen(file_stream):
    file_bytes = np.frombuffer(file_stream.read(), np.uint8)

    # Leer tal cual venga (3 o 4 canales)
    img = cv2.imdecode(file_bytes, cv2.IMREAD_UNCHANGED)

    # Convertir a escala de grises SIEMPRE
    if len(img.shape) == 3:  # Si tiene 3 o 4 canales
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Redimensionar
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))

    # Normalizar
    img = img.astype("float32") / 255.0

    # Expansión de dimensiones: (250,250) → (250,250,1)
    img = np.expand_dims(img, axis=-1)

    # Batch: (250,250,1) → (1,250,250,1)
    img = np.expand_dims(img, axis=0)

    return img


@app.route('/predecir', methods=['POST'])
def predecir():
    if 'file' not in request.files: return jsonify({'error': 'Falta imagen'}), 400
    file = request.files['file']
    
    try:
        img = procesar_imagen(file)
        prediccion = modelo.predict(img)
        resultado = float(prediccion[0][0])
        
        # --- LÓGICA SIMPLE Y DIRECTA ---
        # 0 = Alzheimer, 1 = Sano
        
        # Umbral de decisión (puedes moverlo a 0.6 si quieres ser más estricto)
        UMBRAL = 0.5 
        
        if resultado < UMBRAL:
            diagnostico = "Con Posible Alzheimer"
            color = "rojo"
        else:
            diagnostico = "Sano"
            color = "verde"


        return jsonify({
            'diagnostico': diagnostico,
            'color_code': color,
            'raw_value': resultado
        })

    except Exception as e:
        print(f"Error: {e}")
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True, port=5000)