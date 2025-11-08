"""
Script de entrenamiento para el modelo de reconocimiento de útiles escolares.
Utiliza Transfer Learning con MobileNetV2.
"""
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping
import json
from pathlib import Path
import matplotlib.pyplot as plt

# ===========================================
# 1️⃣ Configuración inicial
# ===========================================
# Usar pathlib para manejo de rutas multiplataforma
BASE_DIR = Path(__file__).parent.parent
DATA_DIR = BASE_DIR / "imagenes"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"

IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 25
MODEL_PATH = MODELS_DIR / "best_model.h5"
HISTORY_PATH = REPORTS_DIR / "training_history.json"

# Crear carpetas si no existen
MODELS_DIR.mkdir(exist_ok=True)
REPORTS_DIR.mkdir(exist_ok=True)

# Verificar que existe el directorio de datos
if not DATA_DIR.exists():
    raise FileNotFoundError(f"❌ No se encontró el directorio de datos: {DATA_DIR}")

# ===========================================
# 2️⃣ Preprocesamiento y augmentación
# ===========================================
train_datagen = ImageDataGenerator(
    rescale=1.0/255,
    rotation_range=15,
    width_shift_range=0.1,
    height_shift_range=0.1,
    zoom_range=0.1,
    horizontal_flip=True,
    validation_split=0.2  # 80% train, 20% validación
)

train_gen = train_datagen.flow_from_directory(
    str(DATA_DIR),
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    subset="training"
)

val_gen = train_datagen.flow_from_directory(
    str(DATA_DIR),
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    subset="validation"
)

num_classes = len(train_gen.class_indices)
print(f"\n📊 Clases detectadas: {train_gen.class_indices}")
print(f"📊 Número de clases: {num_classes}")
print(f"📊 Imágenes de entrenamiento: {train_gen.samples}")
print(f"📊 Imágenes de validación: {val_gen.samples}")

# ===========================================
# 3️⃣ Modelo: Transfer Learning (MobileNetV2)
# ===========================================
base_model = MobileNetV2(
    weights="imagenet",
    include_top=False,
    input_shape=(*IMG_SIZE, 3)
)

# Congelamos las capas base
base_model.trainable = False

# Capa superior personalizada
model = models.Sequential([
    base_model,
    layers.GlobalAveragePooling2D(),
    layers.Dropout(0.3),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.2),
    layers.Dense(num_classes, activation='softmax')
])

model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()

# ===========================================
# 4️⃣ Callbacks
# ===========================================
callbacks = [
    ModelCheckpoint(
        str(MODEL_PATH), 
        monitor='val_accuracy', 
        save_best_only=True, 
        verbose=1,
        save_weights_only=False
    ),
    EarlyStopping(
        monitor='val_loss', 
        patience=5, 
        restore_best_weights=True, 
        verbose=1
    )
]

# ===========================================
# 5️⃣ Entrenamiento
# ===========================================
print("\n🚀 Iniciando entrenamiento...")
history = model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=EPOCHS,
    callbacks=callbacks,
    verbose=1
)

# ===========================================
# 6️⃣ Guardar modelo final, clases e historial
# ===========================================
# El modelo ya fue guardado por ModelCheckpoint, pero guardamos el final también
final_model_path = MODELS_DIR / "final_model.h5"
model.save(str(final_model_path))
print(f"\n✅ Modelo final guardado en {final_model_path}")

# Guardar el mapeo de clases
class_indices_path = MODELS_DIR / "class_indices.json"
with open(class_indices_path, "w", encoding='utf-8') as f:
    json.dump(train_gen.class_indices, f, indent=4, ensure_ascii=False)
print(f"📁 Mapeo de clases guardado en {class_indices_path}")

# Guardar historial de entrenamiento
history_dict = {key: [float(val) for val in values] 
                for key, values in history.history.items()}
with open(HISTORY_PATH, "w", encoding='utf-8') as f:
    json.dump(history_dict, f, indent=4)
print(f"📊 Historial de entrenamiento guardado en {HISTORY_PATH}")

# ===========================================
# 7️⃣ Visualizar historial de entrenamiento
# ===========================================
def plot_training_history(history):
    """Visualiza el historial de entrenamiento."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    
    # Accuracy
    axes[0].plot(history.history['accuracy'], label='Train Accuracy')
    axes[0].plot(history.history['val_accuracy'], label='Val Accuracy')
    axes[0].set_title('Model Accuracy')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Accuracy')
    axes[0].legend()
    axes[0].grid(True)
    
    # Loss
    axes[1].plot(history.history['loss'], label='Train Loss')
    axes[1].plot(history.history['val_loss'], label='Val Loss')
    axes[1].set_title('Model Loss')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Loss')
    axes[1].legend()
    axes[1].grid(True)
    
    plt.tight_layout()
    history_plot_path = REPORTS_DIR / "training_history.png"
    plt.savefig(history_plot_path, dpi=150, bbox_inches='tight')
    print(f"📈 Gráfico de historial guardado en {history_plot_path}")
    plt.close()

plot_training_history(history)

print("\n✅ Entrenamiento completado exitosamente!")
