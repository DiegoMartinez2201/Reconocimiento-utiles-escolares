# 🚀 Guía de Ejecución en Visual Studio Code

Esta guía te ayudará a ejecutar el proyecto de reconocimiento de útiles escolares en Visual Studio Code.

## 📋 Prerrequisitos

1. **Python instalado** (versión 3.8 o superior)
2. **Visual Studio Code** con la extensión de Python instalada
3. **Git** (opcional, para clonar el repositorio)

## 🔧 Configuración Inicial

### Paso 1: Abrir el proyecto en VS Code

1. Abre Visual Studio Code
2. Ve a `File > Open Folder...`
3. Selecciona la carpeta `reconocimiento-utiles-escolares`

### Paso 2: Crear y activar entorno virtual

Abre la terminal integrada en VS Code (`Terminal > New Terminal` o `` Ctrl+` ``) y ejecuta:

**En Windows (PowerShell):**
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

**En Windows (CMD):**
```cmd
python -m venv venv
venv\Scripts\activate.bat
```

**En Linux/Mac:**
```bash
python3 -m venv venv
source venv/bin/activate
```

### Paso 3: Instalar dependencias

Con el entorno virtual activado, ejecuta:

```bash
pip install -r requirements.txt
```

Verás que el prompt de la terminal cambia a `(venv)` cuando el entorno está activado.

## 🎯 Formas de Ejecutar los Scripts

### Método 1: Usando el Panel de Ejecución (Recomendado) ⭐

1. Presiona `F5` o ve a `Run > Start Debugging`
2. Selecciona la configuración que quieres ejecutar:
   - **🚀 Entrenar Modelo (train.py)** - Para entrenar el modelo
   - **📊 Evaluar Modelo (evaluate.py)** - Para evaluar el modelo entrenado
   - **🎯 Demo - Predicción (demo.py)** - Para probar con una imagen
   - **🎯 Demo - Predicción (Top 5)** - Para ver las top 5 predicciones

### Método 2: Usando la Terminal Integrada

Abre la terminal integrada (`Terminal > New Terminal` o `` Ctrl+` ``) y ejecuta:

#### Entrenar el modelo:
```bash
cd src
python train.py
```

#### Evaluar el modelo:
```bash
cd src
python evaluate.py
```

#### Ejecutar demo (imagen por defecto):
```bash
cd src
python demo.py
```

#### Ejecutar demo con imagen personalizada:
```bash
cd src
python demo.py --imagen ../prueba/lapiz17.jpg
```

#### Ejecutar demo con top 5 predicciones:
```bash
cd src
python demo.py --imagen ../prueba/lapiz17.jpg --top-k 5
```

### Método 3: Ejecutar desde el Explorador de Archivos

1. Navega al archivo que quieres ejecutar en el panel izquierdo
2. Haz clic derecho sobre el archivo (ej: `train.py`)
3. Selecciona `Run Python File in Terminal`

## 📝 Ejemplos de Uso

### Ejemplo 1: Entrenar un nuevo modelo

1. Asegúrate de tener imágenes en la carpeta `imagenes/` organizadas por clases
2. Ejecuta `train.py` usando cualquiera de los métodos anteriores
3. El modelo se guardará en `models/best_model.h5`
4. Los gráficos de entrenamiento se guardarán en `reports/training_history.png`

### Ejemplo 2: Evaluar el modelo

1. Asegúrate de tener un modelo entrenado en `models/best_model.h5`
2. Ejecuta `evaluate.py`
3. Verás:
   - Reporte de clasificación en consola
   - Matriz de confusión guardada en `reports/confusion_matrix.png`
   - Reporte JSON en `reports/classification_report.json`

### Ejemplo 3: Probar con una imagen

```bash
cd src
python demo.py --imagen ../prueba/lapiz17.jpg --top-k 3
```

O simplemente:
```bash
cd src
python demo.py
```

## 🐛 Solución de Problemas

### Error: "No module named 'tensorflow'"

**Solución:** Asegúrate de que el entorno virtual esté activado y las dependencias instaladas:
```bash
pip install -r requirements.txt
```

### Error: "No se encontró el directorio de datos"

**Solución:** Verifica que la carpeta `imagenes/` existe en la raíz del proyecto con las subcarpetas de clases.

### Error: "No se encontró el modelo"

**Solución:** Primero debes entrenar el modelo ejecutando `train.py`.

### El gráfico no se muestra

**Solución:** Si estás en modo remoto o sin GUI, usa el flag `--no-mostrar`:
```bash
python demo.py --imagen ../prueba/lapiz17.jpg --no-mostrar
```

## 💡 Tips

1. **Usa el panel de ejecución (F5)** para una experiencia más cómoda
2. **Revisa la terminal integrada** para ver los mensajes de progreso
3. **Los gráficos se guardan automáticamente** en la carpeta `reports/`
4. **Puedes cambiar los parámetros** editando directamente los archivos `.py` o usando `config.py`

## 📚 Recursos Adicionales

- Lee el `README.md` para más información sobre el proyecto
- Revisa `src/config.py` para ver todas las configuraciones disponibles
- Los reportes se guardan en `reports/` después de cada ejecución

---

¡Listo para empezar! 🎉

