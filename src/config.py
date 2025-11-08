"""
Archivo de configuración centralizado para el proyecto de reconocimiento de útiles escolares.
Todas las rutas y parámetros principales están definidos aquí.
"""
from pathlib import Path

# ===========================================
# Rutas del proyecto
# ===========================================
BASE_DIR = Path(__file__).parent.parent

# Directorios
DATA_DIR = BASE_DIR / "imagenes"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"
PRUEBA_DIR = BASE_DIR / "prueba"

# Archivos del modelo
MODEL_PATH = MODELS_DIR / "best_model.h5"
FINAL_MODEL_PATH = MODELS_DIR / "final_model.h5"
CLASS_INDICES_PATH = MODELS_DIR / "class_indices.json"

# Archivos de reportes
CLASSIFICATION_REPORT_PATH = REPORTS_DIR / "classification_report.json"
CONFUSION_MATRIX_PATH = REPORTS_DIR / "confusion_matrix.png"
TRAINING_HISTORY_PATH = REPORTS_DIR / "training_history.json"
TRAINING_HISTORY_PLOT_PATH = REPORTS_DIR / "training_history.png"

# ===========================================
# Parámetros de entrenamiento
# ===========================================
IMG_SIZE = (224, 224)  # Tamaño de las imágenes de entrada
BATCH_SIZE = 32        # Tamaño del batch
EPOCHS = 25            # Número máximo de épocas
VALIDATION_SPLIT = 0.2  # 20% para validación, 80% para entrenamiento

# ===========================================
# Parámetros de Data Augmentation
# ===========================================
AUGMENTATION_CONFIG = {
    'rescale': 1.0/255,
    'rotation_range': 15,
    'width_shift_range': 0.1,
    'height_shift_range': 0.1,
    'zoom_range': 0.1,
    'horizontal_flip': True,
    'validation_split': VALIDATION_SPLIT
}

# ===========================================
# Parámetros del modelo
# ===========================================
BASE_MODEL = 'MobileNetV2'  # Modelo base para transfer learning
BASE_MODEL_WEIGHTS = 'imagenet'
BASE_MODEL_TRAINABLE = False  # Congelar capas base inicialmente

# Arquitectura de capas personalizadas
CUSTOM_LAYERS = {
    'dropout_1': 0.3,
    'dense_1_units': 128,
    'dense_1_activation': 'relu',
    'dropout_2': 0.2
}

# Compilación del modelo
OPTIMIZER = 'adam'
LOSS = 'categorical_crossentropy'
METRICS = ['accuracy']

# ===========================================
# Callbacks
# ===========================================
EARLY_STOPPING_PATIENCE = 5
EARLY_STOPPING_MONITOR = 'val_loss'
MODEL_CHECKPOINT_MONITOR = 'val_accuracy'

# ===========================================
# Parámetros de evaluación
# ===========================================
EVALUATION_BATCH_SIZE = 32

# ===========================================
# Parámetros de demo
# ===========================================
DEFAULT_IMAGE_PATH = PRUEBA_DIR / "lapiz17.jpg"
DEFAULT_TOP_K = 3

# ===========================================
# Funciones auxiliares
# ===========================================
def crear_directorios():
    """Crea todos los directorios necesarios si no existen."""
    MODELS_DIR.mkdir(exist_ok=True)
    REPORTS_DIR.mkdir(exist_ok=True)
    PRUEBA_DIR.mkdir(exist_ok=True)

