"""
Script de demostración para predecir útiles escolares en imágenes.
Permite predecir una imagen y mostrar las top-k predicciones con sus probabilidades.
"""
import argparse
import cv2
import numpy as np
import tensorflow as tf
import json
from tensorflow.keras.preprocessing import image
import matplotlib.pyplot as plt
from pathlib import Path
import sys

# ================================
# 1️⃣ Rutas y configuraciones
# ================================
BASE_DIR = Path(__file__).parent.parent
MODEL_PATH = BASE_DIR / "models" / "best_model.h5"
CLASS_INDICES_PATH = BASE_DIR / "models" / "class_indices.json"
IMG_SIZE = (224, 224)  # Debe coincidir con el tamaño usado en train.py

# ================================
# 2️⃣ Cargar modelo y clases
# ================================
def cargar_modelo():
    """Carga el modelo y las clases desde los archivos guardados."""
    print("📦 Cargando modelo y clases...")
    
    if not MODEL_PATH.exists():
        print(f"❌ Error: No se encontró el modelo en {MODEL_PATH}")
        sys.exit(1)
    
    if not CLASS_INDICES_PATH.exists():
        print(f"❌ Error: No se encontró el archivo de clases en {CLASS_INDICES_PATH}")
        sys.exit(1)
    
    try:
        model = tf.keras.models.load_model(str(MODEL_PATH))
        print(f"✅ Modelo cargado desde {MODEL_PATH}")
    except Exception as e:
        print(f"❌ Error al cargar el modelo: {e}")
        sys.exit(1)
    
    try:
        with open(CLASS_INDICES_PATH, "r", encoding='utf-8') as f:
            class_indices = json.load(f)
        # Invertimos el diccionario: índice → nombre
        class_labels = {v: k for k, v in class_indices.items()}
        print(f"✅ Clases cargadas: {list(class_indices.keys())}")
        return model, class_labels
    except Exception as e:
        print(f"❌ Error al cargar las clases: {e}")
        sys.exit(1)

# ================================
# 3️⃣ Función de predicción
# ================================
def predecir_imagen(ruta_imagen, model, class_labels, top_k=3):
    """
    Predice la clase de una imagen.
    
    Args:
        ruta_imagen: Ruta a la imagen
        model: Modelo de TensorFlow
        class_labels: Diccionario de índices a nombres de clases
        top_k: Número de top predicciones a retornar
    
    Returns:
        Tupla con (imagen original, lista de predicciones con probabilidades)
    """
    if not Path(ruta_imagen).exists():
        raise FileNotFoundError(f"❌ No se encontró la imagen: {ruta_imagen}")
    
    # Cargar imagen y preprocesar
    try:
        img = image.load_img(ruta_imagen, target_size=IMG_SIZE)
        img_array = image.img_to_array(img) / 255.0
        img_array = np.expand_dims(img_array, axis=0)
    except Exception as e:
        raise ValueError(f"❌ Error al cargar la imagen: {e}")
    
    # Predicción
    try:
        preds = model.predict(img_array, verbose=0)[0]
    except Exception as e:
        raise ValueError(f"❌ Error al generar predicción: {e}")
    
    # Obtener top-k predicciones
    top_indices = np.argsort(preds)[::-1][:top_k]
    predicciones = [
        {
            'clase': class_labels[idx],
            'probabilidad': float(preds[idx]),
            'porcentaje': float(preds[idx] * 100)
        }
        for idx in top_indices
    ]
    
    # Cargar imagen original para visualización
    img_original = cv2.imread(ruta_imagen)
    if img_original is None:
        raise ValueError(f"❌ No se pudo leer la imagen: {ruta_imagen}")
    img_original = cv2.cvtColor(img_original, cv2.COLOR_BGR2RGB)
    
    return img_original, predicciones

# ================================
# 4️⃣ Mostrar imagen con resultado
# ================================
def mostrar_resultado(ruta_imagen, model, class_labels, top_k=3, mostrar_grafico=True):
    """
    Muestra la imagen con las predicciones.
    
    Args:
        ruta_imagen: Ruta a la imagen
        model: Modelo de TensorFlow
        class_labels: Diccionario de índices a nombres de clases
        top_k: Número de top predicciones a mostrar
        mostrar_grafico: Si True, muestra el gráfico interactivamente
    """
    try:
        img, predicciones = predecir_imagen(ruta_imagen, model, class_labels, top_k)
    except Exception as e:
        print(f"❌ {e}")
        sys.exit(1)
    
    # Imprimir resultados en consola
    print(f"\n{'='*60}")
    print(f"📸 Imagen: {ruta_imagen}")
    print(f"{'='*60}")
    print(f"\n🎯 PREDICCIONES (Top {top_k}):\n")
    for i, pred in enumerate(predicciones, 1):
        barra = "█" * int(pred['porcentaje'] / 2)
        print(f"{i}. {pred['clase'].upper():15s} {pred['porcentaje']:6.2f}% {barra}")
    print(f"\n{'='*60}\n")
    
    # Visualización
    if mostrar_grafico:
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        
        # Imagen con etiqueta
        axes[0].imshow(img)
        axes[0].axis('off')
        clase_principal = predicciones[0]['clase']
        prob_principal = predicciones[0]['porcentaje']
        axes[0].set_title(
            f"Predicción: {clase_principal}\nConfianza: {prob_principal:.2f}%",
            fontsize=14,
            fontweight='bold',
            pad=10
        )
        
        # Gráfico de barras con probabilidades
        clases = [p['clase'] for p in predicciones]
        probabilidades = [p['porcentaje'] for p in predicciones]
        colores = plt.cm.viridis(np.linspace(0.3, 0.9, len(probabilidades)))
        
        bars = axes[1].barh(clases, probabilidades, color=colores)
        axes[1].set_xlabel('Probabilidad (%)', fontsize=12)
        axes[1].set_title('Top-K Predicciones', fontsize=14, fontweight='bold', pad=10)
        axes[1].set_xlim(0, 100)
        axes[1].grid(axis='x', alpha=0.3)
        
        # Agregar valores en las barras
        for i, (bar, prob) in enumerate(zip(bars, probabilidades)):
            axes[1].text(
                prob + 1, i, f'{prob:.2f}%',
                va='center', fontsize=10, fontweight='bold'
            )
        
        plt.tight_layout()
        plt.show()

# ================================
# 5️⃣ Probar demo
# ================================
def main():
    """Función principal con argumentos de línea de comandos."""
    parser = argparse.ArgumentParser(
        description='Demo de reconocimiento de útiles escolares',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Ejemplos de uso:
  python demo.py --imagen ../prueba/lapiz17.jpg
  python demo.py --imagen ../prueba/lapiz17.jpg --top-k 5
  python demo.py --imagen ../prueba/lapiz17.jpg --no-mostrar
        """
    )
    
    parser.add_argument(
        '--imagen',
        type=str,
        default=str(BASE_DIR / "prueba" / "lapiz17.jpg"),
        help='Ruta a la imagen a predecir (default: ../prueba/lapiz17.jpg)'
    )
    
    parser.add_argument(
        '--top-k',
        type=int,
        default=3,
        help='Número de top predicciones a mostrar (default: 3)'
    )
    
    parser.add_argument(
        '--no-mostrar',
        action='store_true',
        help='No mostrar el gráfico interactivo (solo imprimir resultados)'
    )
    
    args = parser.parse_args()
    
    # Cargar modelo
    model, class_labels = cargar_modelo()
    
    # Realizar predicción y mostrar resultados
    mostrar_resultado(
        args.imagen,
        model,
        class_labels,
        top_k=args.top_k,
        mostrar_grafico=not args.no_mostrar
    )

if __name__ == "__main__":
    main()
