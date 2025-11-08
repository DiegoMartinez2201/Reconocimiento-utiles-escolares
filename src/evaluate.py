"""
Script de evaluación para el modelo de reconocimiento de útiles escolares.
Genera reportes de clasificación, matriz de confusión y métricas de rendimiento.
"""
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import load_model
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import json
from pathlib import Path
import sys

# ===========================================
# 1️⃣ Configuración
# ===========================================
BASE_DIR = Path(__file__).parent.parent
DATA_DIR = BASE_DIR / "imagenes"
MODEL_PATH = BASE_DIR / "models" / "best_model.h5"
CLASS_INDICES_PATH = BASE_DIR / "models" / "class_indices.json"
REPORTS_DIR = BASE_DIR / "reports"
IMG_SIZE = (224, 224)
BATCH_SIZE = 32

REPORTS_DIR.mkdir(exist_ok=True)

# Verificar que existen los archivos necesarios
if not MODEL_PATH.exists():
    print(f"❌ Error: No se encontró el modelo en {MODEL_PATH}")
    sys.exit(1)

if not CLASS_INDICES_PATH.exists():
    print(f"❌ Error: No se encontró el archivo de clases en {CLASS_INDICES_PATH}")
    sys.exit(1)

if not DATA_DIR.exists():
    print(f"❌ Error: No se encontró el directorio de datos en {DATA_DIR}")
    sys.exit(1)

# ===========================================
# 2️⃣ Cargar modelo y clases
# ===========================================
print("📦 Cargando modelo y clases...")
try:
    model = load_model(str(MODEL_PATH))
    print(f"✅ Modelo cargado desde {MODEL_PATH}")
except Exception as e:
    print(f"❌ Error al cargar el modelo: {e}")
    sys.exit(1)

try:
    with open(CLASS_INDICES_PATH, "r", encoding='utf-8') as f:
        class_indices = json.load(f)
    class_names = list(class_indices.keys())
    print(f"✅ Clases cargadas: {class_names}")
    print(f"📊 Número de clases: {len(class_names)}")
except Exception as e:
    print(f"❌ Error al cargar las clases: {e}")
    sys.exit(1)

# ===========================================
# 3️⃣ Generador para validación/test
# ===========================================
print("\n📂 Preparando generador de datos...")
datagen = ImageDataGenerator(rescale=1.0/255, validation_split=0.2)

try:
    val_gen = datagen.flow_from_directory(
        str(DATA_DIR),
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        subset="validation",
        shuffle=False
    )
    print(f"✅ Imágenes de validación: {val_gen.samples}")
except Exception as e:
    print(f"❌ Error al crear el generador de datos: {e}")
    sys.exit(1)

# ===========================================
# 4️⃣ Predicciones
# ===========================================
print("\n🔍 Generando predicciones...")
y_true = val_gen.classes
try:
    y_prob = model.predict(val_gen, verbose=1)
    y_pred = np.argmax(y_prob, axis=1)
    print(f"✅ Predicciones completadas para {len(y_pred)} imágenes")
except Exception as e:
    print(f"❌ Error al generar predicciones: {e}")
    sys.exit(1)

# ===========================================
# 5️⃣ Reporte de métricas
# ===========================================
print("\n📊 Reporte de clasificación:")
try:
    report = classification_report(y_true, y_pred, target_names=class_names, output_dict=True)
    print(classification_report(y_true, y_pred, target_names=class_names))
    
    # Guardar reporte en JSON
    report_path = REPORTS_DIR / "classification_report.json"
    with open(report_path, "w", encoding='utf-8') as f:
        json.dump(report, f, indent=4, ensure_ascii=False)
    print(f"✅ Reporte guardado en {report_path}")
except Exception as e:
    print(f"❌ Error al generar el reporte: {e}")
    sys.exit(1)

# ===========================================
# 6️⃣ Matriz de confusión
# ===========================================
print("\n📊 Generando matriz de confusión...")
try:
    cm = confusion_matrix(y_true, y_pred)
    
    # Crear figura más grande y mejor formateada
    plt.figure(figsize=(10, 8))
    sns.heatmap(
        cm, 
        annot=True, 
        fmt="d", 
        cmap="Blues", 
        xticklabels=class_names, 
        yticklabels=class_names,
        cbar_kws={'label': 'Cantidad de muestras'}
    )
    plt.title("Matriz de Confusión", fontsize=16, fontweight='bold', pad=20)
    plt.xlabel("Predicción", fontsize=12)
    plt.ylabel("Etiqueta Real", fontsize=12)
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    
    cm_path = REPORTS_DIR / "confusion_matrix.png"
    plt.savefig(cm_path, dpi=150, bbox_inches='tight')
    print(f"✅ Matriz de confusión guardada en {cm_path}")
    plt.close()  # Cerrar para no mostrar en modo batch
except Exception as e:
    print(f"❌ Error al generar la matriz de confusión: {e}")
    sys.exit(1)

# ===========================================
# 7️⃣ Exactitud global y pérdida
# ===========================================
print("\n📊 Evaluando modelo en conjunto de validación...")
try:
    loss, acc = model.evaluate(val_gen, verbose=1)
    print(f"\n{'='*50}")
    print(f"📈 RESULTADOS FINALES")
    print(f"{'='*50}")
    print(f"✅ Exactitud (Accuracy): {acc*100:.2f}%")
    print(f"✅ Pérdida (Loss): {loss:.4f}")
    print(f"{'='*50}\n")
except Exception as e:
    print(f"❌ Error al evaluar el modelo: {e}")
    sys.exit(1)

print("✅ Evaluación completada exitosamente!")
