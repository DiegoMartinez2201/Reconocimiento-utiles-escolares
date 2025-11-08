# 🎥 Guía de Reconocimiento en Tiempo Real

Esta guía te ayudará a usar el sistema de reconocimiento en tiempo real desde tu cámara web.

## 🚀 Inicio Rápido

### Paso 1: Asegúrate de tener el modelo entrenado

Antes de usar el reconocimiento en tiempo real, necesitas tener un modelo entrenado:

```bash
cd src
python train.py
```

### Paso 2: Ejecutar reconocimiento en tiempo real

**Opción A: Desde VS Code (Recomendado)**
1. Presiona `F5`
2. Selecciona "📹 Reconocimiento en Tiempo Real (realtime.py)"

**Opción B: Desde la terminal**
```bash
cd src
python realtime.py
```

## 🎮 Controles

Una vez que el programa esté ejecutándose, puedes usar estos controles:

| Tecla | Acción |
|-------|--------|
| `q` | Salir del programa |
| `s` | Guardar captura de la pantalla actual |
| `c` | Cambiar intervalo de predicción (1-30) |

## ⚙️ Opciones de Configuración

### Cambiar la cámara

Si tienes múltiples cámaras, puedes especificar cuál usar:

```bash
python realtime.py --camera 1  # Usa la segunda cámara
python realtime.py --camera 2  # Usa la tercera cámara
```

### Ajustar el rendimiento

El script procesa cada N frames para mantener un buen rendimiento. Puedes ajustarlo:

```bash
# Procesar cada frame (más lento pero más preciso)
python realtime.py --interval 1

# Procesar cada 10 frames (más rápido)
python realtime.py --interval 10
```

### Cambiar el umbral de confianza

Solo se mostrarán predicciones con confianza mayor al umbral:

```bash
# Solo mostrar predicciones con >70% de confianza
python realtime.py --threshold 0.7

# Mostrar predicciones con >30% de confianza
python realtime.py --threshold 0.3
```

### Mostrar más predicciones

```bash
# Mostrar las top 5 predicciones
python realtime.py --top-k 5
```

## 📊 Interpretación de la Interfaz

### Panel Superior
- **Título**: "RECONOCIMIENTO DE UTILES ESCOLARES"
- **FPS**: Frames por segundo (rendimiento en tiempo real)

### Predicción Principal
- **Texto grande**: Clase detectada y porcentaje de confianza
- **Barra de color**: 
  - 🟢 Verde: Alta confianza (≥70%)
  - 🟠 Naranja: Confianza media (40-70%)
  - 🔴 Rojo: Baja confianza (<40%)

### Panel Lateral (si hay espacio)
- Muestra las siguientes mejores predicciones (top-k)

### Instrucciones
- Se muestran en la parte inferior de la pantalla

## 💡 Consejos para Mejor Detección

1. **Iluminación adecuada**: Asegúrate de tener buena iluminación
2. **Fondo simple**: Funciona mejor con fondos uniformes
3. **Objeto centrado**: Coloca el útil escolar en el centro del frame
4. **Distancia adecuada**: No muy cerca ni muy lejos (30-50 cm recomendado)
5. **Objeto completo**: Asegúrate de que el objeto esté completamente visible

## 🐛 Solución de Problemas

### La cámara no se abre

**Error**: "No se pudo abrir la cámara"

**Soluciones**:
1. Verifica que la cámara no esté siendo usada por otra aplicación
2. Prueba con otro índice de cámara:
   ```bash
   python realtime.py --camera 1
   ```
3. Reinicia VS Code o la terminal
4. En Windows, verifica los permisos de la cámara en Configuración

### El programa va muy lento

**Soluciones**:
1. Aumenta el intervalo de predicción:
   ```bash
   python realtime.py --interval 10
   ```
2. Cierra otras aplicaciones que usen la cámara
3. Reduce la resolución editando `realtime.py` (línea ~200)

### No detecta correctamente

**Soluciones**:
1. Asegúrate de que el modelo esté bien entrenado
2. Verifica que las condiciones de iluminación sean adecuadas
3. Prueba con diferentes ángulos
4. Reduce el umbral de confianza:
   ```bash
   python realtime.py --threshold 0.3
   ```

### Error: "No se encontró el modelo"

**Solución**: Primero debes entrenar el modelo:
```bash
cd src
python train.py
```

## 📸 Guardar Capturas

Cuando presionas `s`, la captura se guarda en:
```
prueba/captura_0001.jpg
prueba/captura_0002.jpg
...
```

Cada captura incluye:
- El frame completo de la cámara
- Las predicciones visibles en pantalla

## 🔧 Personalización Avanzada

Puedes editar `src/realtime.py` para personalizar:

- **Colores**: Modifica el diccionario `COLORS` (línea ~30)
- **Resolución de cámara**: Cambia `cap.set()` (línea ~280)
- **Tamaño de fuente**: Modifica los parámetros de `cv2.putText()`
- **Posición de elementos**: Ajusta las coordenadas en `dibujar_predicciones()`

## 📝 Ejemplo Completo

```bash
# Iniciar con configuración personalizada
cd src
python realtime.py \
    --camera 0 \
    --interval 5 \
    --threshold 0.5 \
    --top-k 3
```

## 🎯 Casos de Uso

1. **Verificación de útiles escolares**: Coloca cada útil frente a la cámara para verificar
2. **Inventario rápido**: Escanea múltiples objetos
3. **Educación**: Enseñar reconocimiento de objetos
4. **Control de calidad**: Verificar que los objetos sean los correctos

---



