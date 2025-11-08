# 🎓 Guía de Aprendizaje Activo en Tiempo Real

## ¿Qué es el Aprendizaje Activo?

El **aprendizaje activo** te permite **mejorar el modelo en tiempo real** corrigiendo sus errores. Cuando el modelo se confunde, puedes:

1. **Etiquetar manualmente** la imagen correcta
2. **Guardar la imagen etiquetada** en la carpeta correspondiente
3. **Reentrenar el modelo** con todas las imágenes (incluyendo las nuevas)
4. **Mejorar la precisión** del modelo automáticamente

## 🚀 Cómo Usar el Aprendizaje Activo

### Paso 1: Ejecutar Reconocimiento en Tiempo Real

```bash
cd src
python realtime.py
```

### Paso 2: Cuando el Modelo se Confunde

Si ves que el modelo predice incorrectamente:

1. **Presiona 't'** (etiquetar)
2. Verás un menú con las clases disponibles
3. Selecciona el número de la clase **correcta**
4. La imagen se guardará automáticamente en la carpeta correspondiente

### Paso 3: Reentrenar el Modelo

Después de etiquetar varias imágenes incorrectas:

1. **Presiona 'r'** (reentrenar)
2. Confirma que quieres reentrenar (esto tomará varios minutos)
3. El modelo se reentrenará con **todas las imágenes**, incluyendo las nuevas
4. El modelo se recargará automáticamente

### Paso 4: Verificar la Mejora

Después del reentrenamiento, prueba con las mismas imágenes que antes fallaban. Deberías ver una mejora en la precisión.

## 📋 Controles Completos

| Tecla | Acción | Descripción |
|-------|--------|-------------|
| `q` | Salir | Cierra el programa |
| `s` | Guardar captura | Guarda imagen en carpeta `prueba/` |
| `c` | Cambiar intervalo | Ajusta cada cuántos frames procesar |
| `t` | **Etiquetar** | Etiqueta manualmente la imagen actual |
| `r` | **Reentrenar** | Reentrena el modelo con todas las imágenes |
| `l` | Recargar modelo | Recarga el modelo sin reentrenar |

## 🎯 Flujo de Trabajo Recomendado

### Escenario: El Modelo se Confunde

```
1. Modelo predice: "lapices" (pero es realmente "lapicero")
   ↓
2. Presiona 't' → Selecciona "lapicero"
   ↓
3. Imagen guardada en: imagenes/lapicero/realtime_1234567890.jpg
   ↓
4. Repite con más imágenes incorrectas (mínimo 5-10 recomendado)
   ↓
5. Presiona 'r' para reentrenar
   ↓
6. Modelo mejorado automáticamente
```

## 💡 Consejos para Mejor Resultado

### 1. Etiqueta Varias Imágenes

- **Mínimo recomendado**: 5-10 imágenes por clase
- **Ideal**: 20-30 imágenes por clase
- Cuantas más imágenes etiquetes, mejor será el modelo

### 2. Variedad en las Imágenes

Etiqueta imágenes con:
- ✅ Diferentes ángulos
- ✅ Diferentes iluminaciones
- ✅ Diferentes fondos
- ✅ Diferentes objetos de la misma clase

### 3. Reentrena Regularmente

No esperes a tener muchas imágenes. Reentrena cada vez que tengas:
- 5-10 nuevas imágenes etiquetadas
- O cuando notes que el modelo mejora significativamente

### 4. Verifica las Predicciones

Después de reentrenar:
- Prueba con las mismas imágenes que antes fallaban
- Verifica que la precisión haya mejorado
- Si no mejora, etiqueta más imágenes variadas

## 📁 Estructura de Archivos

Las imágenes etiquetadas se guardan en:

```
imagenes/
├── borrador/
│   ├── realtime_1234567890.jpg  ← Nueva imagen etiquetada
│   ├── realtime_1234567891.jpg
│   └── ...
├── cuaderno/
│   ├── realtime_1234567892.jpg
│   └── ...
├── lapicero/
│   ├── realtime_1234567893.jpg
│   └── ...
├── lapices/
│   └── ...
└── mochila/
    └── ...
```

## 🔄 Proceso de Reentrenamiento

Cuando presionas 'r':

1. ✅ Se ejecuta `train.py` automáticamente
2. ✅ Carga **todas las imágenes** de `imagenes/` (incluyendo las nuevas)
3. ✅ Reentrena el modelo desde cero
4. ✅ Guarda el nuevo modelo en `models/best_model.h5`
5. ✅ Recarga el modelo automáticamente

**Tiempo estimado**: 5-15 minutos (depende de tu hardware y cantidad de imágenes)

## ⚠️ Consideraciones Importantes

### Espacio en Disco

- Cada imagen ocupa ~50-200 KB
- Con 100 imágenes nuevas: ~5-20 MB
- Asegúrate de tener espacio suficiente

### Tiempo de Reentrenamiento

- **Primera vez**: Puede tomar 10-20 minutos
- **Reentrenamientos posteriores**: 5-15 minutos
- Depende de:
  - Cantidad total de imágenes
  - Potencia de tu CPU/GPU
  - Tamaño del dataset

### Calidad de las Imágenes

- ✅ Usa imágenes claras y bien iluminadas
- ✅ Asegúrate de que el objeto esté centrado
- ✅ Evita imágenes borrosas o muy oscuras
- ✅ El objeto debe estar completamente visible

## 🎓 Ejemplo Práctico

### Situación Inicial

```
Modelo predice "lapices" cuando es "lapicero" → 70% de las veces
```

### Después de Etiquetar 15 Imágenes

```
1. Etiquetas 15 imágenes de "lapicero" correctamente
2. Reentrenas el modelo
3. Modelo ahora predice correctamente → 95% de las veces
```

### Resultado

✅ **Mejora del 25%** en la precisión para esa clase específica

## 📊 Monitoreo del Progreso

Puedes verificar el progreso:

1. **Durante el reentrenamiento**: Verás el progreso en la consola
2. **Después del reentrenamiento**: Ejecuta `evaluate.py` para ver métricas
3. **En tiempo real**: Observa si las predicciones mejoran

## 🚨 Solución de Problemas

### El modelo no mejora después de reentrenar

**Posibles causas**:
- No hay suficientes imágenes nuevas (necesitas al menos 10-20)
- Las imágenes no son variadas (mismo ángulo, misma iluminación)
- Las imágenes son de baja calidad

**Solución**: Etiqueta más imágenes variadas y de mejor calidad

### El reentrenamiento tarda mucho

**Solución**: 
- Reduce el número de épocas en `train.py` (EPOCHS)
- Usa un intervalo mayor en tiempo real (procesa menos frames)
- Cierra otras aplicaciones que usen CPU/GPU

### Error al guardar imagen

**Solución**:
- Verifica que tengas permisos de escritura en la carpeta `imagenes/`
- Asegúrate de que haya espacio en disco

---



