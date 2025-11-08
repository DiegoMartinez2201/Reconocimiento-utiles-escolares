# Reconocimiento de Útiles Escolares

Sistema de reconocimiento de imágenes para clasificar útiles escolares utilizando Deep Learning con Transfer Learning (MobileNetV2).

## 📋 Descripción

Este proyecto implementa un clasificador de imágenes que puede identificar diferentes tipos de útiles escolares:
- Borrador
- Cuaderno
- Lápices
- Lapicero
- Mochila

El modelo utiliza Transfer Learning con MobileNetV2 como modelo base, optimizado para dispositivos móviles y con buen rendimiento.

## 🚀 Características

- **Transfer Learning**: Utiliza MobileNetV2 pre-entrenado en ImageNet**
- **Data Augmentation**: Aumento de datos para mejorar la generalización
- **Early Stopping**: Detención temprana para evitar sobreajuste
- **Model Checkpointing**: Guardado automático del mejor modelo
- **Evaluación completa**: Reportes de clasificación y matriz de confusión

## 📁 Estructura del Proyecto

```
reconocimiento-utiles-escolares/
├── imagenes/              # Dataset organizado por clases
│   ├── borrador/
│   ├── cuaderno/
│   ├── lapices/
│   ├── lapicero/
│   └── mochila/
├── models/                # Modelos entrenados
│   ├── best_model.h5
│   └── class_indices.json
├── reports/               # Reportes de evaluación
│   ├── classification_report.json
│   └── confusion_matrix.png
├── src/                   # Código fuente
│   ├── train.py          # Script de entrenamiento
│   ├── evaluate.py       # Script de evaluación
│   └── demo.py           # Demo de predicción
├── prueba/                # Imágenes de prueba
├── requirements.txt       # Dependencias
└── README.md             # Este archivo
```

## 🛠️ Instalación

1. Clonar el repositorio:
```bash
git clone <url-del-repositorio>
cd reconocimiento-utiles-escolares
```

2. Crear un entorno virtual (recomendado):
```bash
python -m venv venv
source venv/bin/activate  # En Windows: venv\Scripts\activate
```

3. Instalar dependencias:
```bash
pip install -r requirements.txt
```

## 📖 Uso

### Entrenamiento

Para entrenar el modelo con tus imágenes:

```bash
cd src
python train.py
```

El script:
- Carga las imágenes desde `../imagenes/`
- Divide los datos en 80% entrenamiento y 20% validación
- Entrena el modelo con data augmentation
- Guarda el mejor modelo en `../models/best_model.h5`
- Guarda el mapeo de clases en `../models/class_indices.json`

**Parámetros configurables en `train.py`:**
- `IMG_SIZE`: Tamaño de las imágenes (default: 224x224)
- `BATCH_SIZE`: Tamaño del batch (default: 32)
- `EPOCHS`: Número máximo de épocas (default: 25)

### Evaluación

Para evaluar el modelo entrenado:

```bash
cd src
python evaluate.py
```

Genera:
- Reporte de clasificación (precision, recall, f1-score)
- Matriz de confusión visual
- Exactitud global del modelo

### Demo de Predicción

Para probar el modelo con una imagen:

```bash
cd src
python demo.py --imagen ../prueba/lapiz17.jpg
```

O sin argumentos (usa la imagen por defecto):
```bash
python demo.py
```

**Opciones disponibles:**
- `--imagen`: Ruta a la imagen a predecir
- `--top-k`: Mostrar las top K predicciones (default: 3)

### Reconocimiento en Tiempo Real 🎥

Para usar el reconocimiento en tiempo real desde tu cámara web:

```bash
cd src
python realtime.py
```

**Características:**
- Detección en tiempo real desde la cámara web
- Visualización de predicciones con barras de confianza
- Múltiples predicciones (top-k)
- Indicador de FPS en tiempo real
- Optimizado para rendimiento (procesa cada N frames)

**Opciones disponibles:**
- `--camera`: Índice de la cámara a usar (default: 0)
- `--interval`: Intervalo de frames para procesar (default: 5)
- `--threshold`: Umbral mínimo de confianza (default: 0.5)
- `--top-k`: Número de top predicciones a mostrar (default: 3)

**Controles durante la ejecución:**
- `q`: Salir del programa
- `s`: Guardar captura de la pantalla actual
- `c`: Cambiar intervalo de predicción interactivamente
- `t`: Etiquetar imagenes capturadas
- `r`: Reentrenar el modelo
- `l`: Recargar el modelo
**Ejemplos:**
```bash
# Usar cámara externa (índice 1)
python realtime.py --camera 1

# Procesar cada frame (más lento pero más preciso)
python realtime.py --interval 1

# Aumentar umbral de confianza
python realtime.py --threshold 0.7

# Mostrar top 5 predicciones
python realtime.py --top-k 5
```

## 📊 Resultados

El modelo ha sido entrenado y evaluado con las siguientes métricas:
- **Accuracy**: 100% en el conjunto de validación
- Todas las clases muestran precision, recall y f1-score de 1.0

*Nota: Estos resultados pueden variar según el dataset utilizado.*

## 🔧 Configuración

Puedes modificar los siguientes parámetros en los scripts:

**train.py:**
- Tamaño de imagen: `IMG_SIZE = (224, 224)`
- Batch size: `BATCH_SIZE = 32`
- Épocas: `EPOCHS = 25`
- Porcentaje de validación: `validation_split=0.2`

**Data Augmentation:**
- Rotación: `rotation_range=15`
- Desplazamiento: `width_shift_range=0.1`, `height_shift_range=0.1`
- Zoom: `zoom_range=0.1`
- Flip horizontal: `horizontal_flip=True`

## 📝 Notas

- Asegúrate de tener suficientes imágenes por clase (mínimo 20-30 recomendado)
- Las imágenes deben estar organizadas en carpetas por clase dentro de `imagenes/`
- El modelo utiliza MobileNetV2, optimizado para velocidad y eficiencia
- Se recomienda usar GPU para entrenamiento más rápido

## 🤝 Contribuciones

Las contribuciones son bienvenidas. Por favor:
1. Fork el proyecto
2. Crea una rama para tu feature (`git checkout -b feature/AmazingFeature`)
3. Commit tus cambios (`git commit -m 'Add some AmazingFeature'`)
4. Push a la rama (`git push origin feature/AmazingFeature`)
5. Abre un Pull Request

## 📄 Licencia

Este proyecto es de uso educativo.

## 👨‍💻 Autor

Diego Martinez

