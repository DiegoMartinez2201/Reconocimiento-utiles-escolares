"""
Script de reconocimiento en tiempo real desde la cámara web.
Detecta útiles escolares en tiempo real usando el modelo entrenado.
"""
import cv2
import numpy as np
import tensorflow as tf
import json
from pathlib import Path
import sys
import argparse
from collections import deque
import time

# Verificar soporte de GUI en OpenCV
try:
    # Intentar crear una ventana de prueba
    test_window = cv2.namedWindow('test', cv2.WINDOW_NORMAL)
    cv2.destroyWindow('test')
    GUI_AVAILABLE = True
except:
    GUI_AVAILABLE = False
    print("⚠️ Advertencia: OpenCV no tiene soporte de GUI. Usando modo sin ventana.")
    print("💡 Solución: Ejecuta: pip uninstall opencv-python && pip install opencv-contrib-python")

# ================================
# 1️⃣ Rutas y configuraciones
# ================================
BASE_DIR = Path(__file__).parent.parent
MODEL_PATH = BASE_DIR / "models" / "best_model.h5"
CLASS_INDICES_PATH = BASE_DIR / "models" / "class_indices.json"
DATA_DIR = BASE_DIR / "imagenes"  # Carpeta para guardar imágenes etiquetadas
IMG_SIZE = (224, 224)  # Debe coincidir con el tamaño usado en train.py

# Configuración de la cámara
CAMERA_INDEX = 0  # 0 para cámara por defecto, cambiar si tienes múltiples cámaras
FPS_TARGET = 30
PREDICTION_INTERVAL = 5  # Procesar cada N frames para mejor rendimiento
CONFIDENCE_THRESHOLD = 0.5  # Umbral mínimo de confianza para mostrar predicción

# Colores para visualización (BGR para OpenCV)
COLORS = {
    'text': (255, 255, 255),
    'background': (0, 0, 0),
    'high_confidence': (0, 255, 0),  # Verde
    'medium_confidence': (0, 165, 255),  # Naranja
    'low_confidence': (0, 0, 255),  # Rojo
    'border': (255, 255, 0),  # Amarillo
    'bbox': (0, 255, 255)  # Cyan para el rectángulo del objeto
}

# ================================
# 2️⃣ Cargar modelo y clases
# ================================
def cargar_modelo():
    """Carga el modelo y las clases desde los archivos guardados."""
    print("📦 Cargando modelo y clases...")
    
    if not MODEL_PATH.exists():
        print(f"❌ Error: No se encontró el modelo en {MODEL_PATH}")
        print("💡 Ejecuta primero train.py para entrenar el modelo")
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
        class_names = list(class_indices.keys())
        print(f"✅ Clases cargadas: {class_names}")
        return model, class_labels, class_names
    except Exception as e:
        print(f"❌ Error al cargar las clases: {e}")
        sys.exit(1)

def guardar_imagen_etiquetada(frame, clase, class_names):
    """
    Guarda una imagen etiquetada en la carpeta correspondiente.
    
    Args:
        frame: Frame de video a guardar
        clase: Nombre de la clase (debe estar en class_names)
        class_names: Lista de nombres de clases válidas
    """
    if clase not in class_names:
        print(f"❌ Clase '{clase}' no es válida. Clases disponibles: {class_names}")
        return False
    
    # Crear carpeta si no existe
    clase_dir = DATA_DIR / clase
    clase_dir.mkdir(parents=True, exist_ok=True)
    
    # Generar nombre único para la imagen
    timestamp = int(time.time() * 1000)
    imagen_path = clase_dir / f"realtime_{timestamp}.jpg"
    
    # Guardar imagen
    cv2.imwrite(str(imagen_path), frame)
    print(f"✅ Imagen guardada en: {imagen_path}")
    return True

def etiquetar_imagen(frame, class_names, predicciones_actuales):
    """
    Permite al usuario etiquetar manualmente una imagen.
    
    Args:
        frame: Frame de video a etiquetar
        class_names: Lista de nombres de clases disponibles
        predicciones_actuales: Predicciones actuales del modelo
    """
    print("\n" + "="*60)
    print("🏷️  ETIQUETAR IMAGEN")
    print("="*60)
    
    if predicciones_actuales:
        print("\n📊 Predicciones actuales del modelo:")
        for i, pred in enumerate(predicciones_actuales, 1):
            print(f"  {i}. {pred['clase']}: {pred['porcentaje']:.1f}%")
    
    print("\n📋 Clases disponibles:")
    for i, clase in enumerate(class_names, 1):
        print(f"  {i}. {clase}")
    print("  0. Cancelar")
    print("="*60)
    
    try:
        opcion = input("\n📝 Selecciona el número de la clase correcta: ").strip()
        
        if opcion == "0":
            print("❌ Etiquetado cancelado")
            return False
        
        indice = int(opcion) - 1
        if 0 <= indice < len(class_names):
            clase_seleccionada = class_names[indice]
            if guardar_imagen_etiquetada(frame, clase_seleccionada, class_names):
                print(f"✅ Imagen etiquetada como '{clase_seleccionada}'")
                return True
        else:
            print(f"❌ Opción inválida. Debe estar entre 1 y {len(class_names)}")
            return False
    except ValueError:
        print("❌ Entrada inválida. Debe ser un número.")
        return False
    except KeyboardInterrupt:
        print("\n❌ Etiquetado cancelado")
        return False

def reentrenar_modelo():
    """
    Reentrena el modelo con todas las imágenes disponibles (incluyendo las nuevas).
    """
    print("\n" + "="*60)
    print("🔄 REENTRENAR MODELO")
    print("="*60)
    print("\n⚠️  Esto tomará varios minutos...")
    respuesta = input("¿Deseas continuar? (s/n): ").strip().lower()
    
    if respuesta != 's':
        print("❌ Reentrenamiento cancelado")
        return False
    
    print("\n🚀 Iniciando reentrenamiento...")
    print("💡 Esto ejecutará train.py con todas las imágenes disponibles")
    
    try:
        import subprocess
        import os
        
        # Cambiar al directorio src
        script_path = BASE_DIR / "src" / "train.py"
        result = subprocess.run(
            [sys.executable, str(script_path)],
            cwd=str(BASE_DIR / "src"),
            capture_output=False,
            text=True
        )
        
        if result.returncode == 0:
            print("\n✅ Reentrenamiento completado exitosamente!")
            print("💡 Recarga el modelo presionando 'l' o reinicia el programa")
            return True
        else:
            print("\n❌ Error durante el reentrenamiento")
            return False
    except Exception as e:
        print(f"\n❌ Error al ejecutar reentrenamiento: {e}")
        return False

# ================================
# 3️⃣ Funciones de procesamiento
# ================================
def preprocesar_frame(frame, target_size=IMG_SIZE):
    """
    Preprocesa un frame de video para la predicción.
    
    Args:
        frame: Frame de video (BGR)
        target_size: Tamaño objetivo para redimensionar
    
    Returns:
        Array preprocesado listo para el modelo
    """
    # Convertir BGR a RGB
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    # Redimensionar
    frame_resized = cv2.resize(frame_rgb, target_size)
    # Normalizar a [0, 1]
    frame_normalized = frame_resized.astype(np.float32) / 255.0
    # Expandir dimensión para batch
    frame_batch = np.expand_dims(frame_normalized, axis=0)
    return frame_batch

def predecir_frame(frame, model, class_labels, top_k=3):
    """
    Predice la clase de un frame.
    
    Args:
        frame: Frame de video
        model: Modelo de TensorFlow
        class_labels: Diccionario de índices a nombres de clases
        top_k: Número de top predicciones
    
    Returns:
        Lista de predicciones con probabilidades
    """
    # Preprocesar frame
    frame_preprocessed = preprocesar_frame(frame)
    
    # Predicción
    preds = model.predict(frame_preprocessed, verbose=0)[0]
    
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
    
    return predicciones

# ================================
# 4️⃣ Funciones de visualización
# ================================
def obtener_color_confianza(porcentaje):
    """Retorna el color según el nivel de confianza."""
    if porcentaje >= 70:
        return COLORS['high_confidence']
    elif porcentaje >= 40:
        return COLORS['medium_confidence']
    else:
        return COLORS['low_confidence']

def detectar_objeto(frame, metodo='contornos'):
    """
    Detecta el objeto más prominente en el frame y retorna su bounding box.
    
    Args:
        frame: Frame de video (BGR)
        metodo: Método de detección ('contornos', 'centro', 'movimiento')
    
    Returns:
        Tupla (x, y, w, h) del bounding box, o None si no se detecta
    """
    h, w = frame.shape[:2]
    
    if metodo == 'centro':
        # Método simple: rectángulo en el centro (asumiendo objeto centrado)
        center_x, center_y = w // 2, h // 2
        bbox_w, bbox_h = int(w * 0.6), int(h * 0.6)
        x = center_x - bbox_w // 2
        y = center_y - bbox_h // 2
        return (x, y, bbox_w, bbox_h)
    
    elif metodo == 'contornos':
        # Método avanzado: detección de contornos
        try:
            # Convertir a escala de grises
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            
            # Aplicar blur para reducir ruido
            blurred = cv2.GaussianBlur(gray, (5, 5), 0)
            
            # Detección de bordes (Canny)
            edges = cv2.Canny(blurred, 50, 150)
            
            # Dilatar para conectar bordes cercanos
            kernel = np.ones((5, 5), np.uint8)
            dilated = cv2.dilate(edges, kernel, iterations=2)
            
            # Encontrar contornos
            contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            if len(contours) > 0:
                # Encontrar el contorno más grande (objeto principal)
                largest_contour = max(contours, key=cv2.contourArea)
                area = cv2.contourArea(largest_contour)
                
                # Filtrar contornos muy pequeños (ruido)
                min_area = (w * h) * 0.05  # Al menos 5% del frame
                if area > min_area:
                    # Obtener bounding box
                    x, y, w_bbox, h_bbox = cv2.boundingRect(largest_contour)
                    
                    # Expandir un poco el rectángulo
                    padding = 10
                    x = max(0, x - padding)
                    y = max(0, y - padding)
                    w_bbox = min(w - x, w_bbox + 2 * padding)
                    h_bbox = min(h - y, h_bbox + 2 * padding)
                    
                    return (x, y, w_bbox, h_bbox)
        except Exception as e:
            # Si hay error, usar método centro
            pass
    
    elif metodo == 'movimiento':
        # Método de detección de movimiento (requiere frame anterior)
        # Por ahora, usar método centro
        pass
    
    # Si no se detecta nada, retornar None
    return None

def dibujar_bounding_box(frame, bbox, color, grosor=3, etiqueta=None):
    """
    Dibuja un rectángulo alrededor del objeto detectado.
    
    Args:
        frame: Frame de video
        bbox: Tupla (x, y, w, h) del bounding box
        color: Color del rectángulo (BGR)
        grosor: Grosor de las líneas
        etiqueta: Texto opcional para mostrar arriba del rectángulo
    """
    if bbox is None:
        return
    
    x, y, w, h = bbox
    
    # Dibujar rectángulo
    cv2.rectangle(frame, (x, y), (x + w, y + h), color, grosor)
    
    # Dibujar esquinas decorativas
    corner_length = min(w, h) // 4
    # Esquina superior izquierda
    cv2.line(frame, (x, y), (x + corner_length, y), color, grosor)
    cv2.line(frame, (x, y), (x, y + corner_length), color, grosor)
    # Esquina superior derecha
    cv2.line(frame, (x + w, y), (x + w - corner_length, y), color, grosor)
    cv2.line(frame, (x + w, y), (x + w, y + corner_length), color, grosor)
    # Esquina inferior izquierda
    cv2.line(frame, (x, y + h), (x + corner_length, y + h), color, grosor)
    cv2.line(frame, (x, y + h), (x, y + h - corner_length), color, grosor)
    # Esquina inferior derecha
    cv2.line(frame, (x + w, y + h), (x + w - corner_length, y + h), color, grosor)
    cv2.line(frame, (x + w, y + h), (x + w, y + h - corner_length), color, grosor)
    
    # Dibujar etiqueta si se proporciona
    if etiqueta:
        # Fondo para el texto
        (text_w, text_h), _ = cv2.getTextSize(etiqueta, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(frame, (x, y - text_h - 10), (x + text_w + 10, y), color, -1)
        # Texto
        cv2.putText(frame, etiqueta, (x + 5, y - 5), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

def dibujar_predicciones(frame, predicciones, fps=0, mostrar_bbox=True):
    """
    Dibuja las predicciones sobre el frame.
    
    Args:
        frame: Frame de video
        predicciones: Lista de predicciones
        fps: FPS actual
        mostrar_bbox: Si True, muestra el rectángulo del objeto detectado
    """
    h, w = frame.shape[:2]
    
    # Detectar objeto y dibujar bounding box
    if mostrar_bbox:
        bbox = None
        color_bbox = COLORS['bbox']
        etiqueta_bbox = None
        
        if predicciones and predicciones[0]['porcentaje'] >= CONFIDENCE_THRESHOLD * 100:
            # Intentar detectar el objeto
            bbox = detectar_objeto(frame, metodo='contornos')
            
            # Si no se detecta con contornos, usar método centro
            if bbox is None:
                bbox = detectar_objeto(frame, metodo='centro')
            
            # Color del bbox según confianza
            pred_principal = predicciones[0]
            color_bbox = obtener_color_confianza(pred_principal['porcentaje'])
            etiqueta_bbox = f"{pred_principal['clase'].upper()}"
        
        # Dibujar bounding box
        if bbox:
            dibujar_bounding_box(frame, bbox, color_bbox, grosor=3, etiqueta=etiqueta_bbox)
    
    # Fondo semitransparente para el texto
    overlay = frame.copy()
    
    # Panel de información superior
    panel_height = 120
    cv2.rectangle(overlay, (0, 0), (w, panel_height), COLORS['background'], -1)
    cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
    
    # Título
    cv2.putText(frame, "RECONOCIMIENTO DE UTILES ESCOLARES", 
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, COLORS['text'], 2)
    
    # FPS
    cv2.putText(frame, f"FPS: {fps:.1f}", 
                (w - 150, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLORS['text'], 2)
    
    # Predicción principal
    if predicciones and predicciones[0]['porcentaje'] >= CONFIDENCE_THRESHOLD * 100:
        pred_principal = predicciones[0]
        color = obtener_color_confianza(pred_principal['porcentaje'])
        
        # Texto grande para la predicción principal
        texto_principal = f"{pred_principal['clase'].upper()}: {pred_principal['porcentaje']:.1f}%"
        cv2.putText(frame, texto_principal, 
                    (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3)
        
        # Barra de confianza
        bar_width = int((pred_principal['porcentaje'] / 100) * (w - 20))
        cv2.rectangle(frame, (10, 85), (10 + bar_width, 100), color, -1)
        cv2.rectangle(frame, (10, 85), (w - 10, 100), COLORS['text'], 2)
    else:
        cv2.putText(frame, "Coloca un util escolar frente a la camara", 
                    (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.8, COLORS['text'], 2)
    
    # Top predicciones en panel lateral (si hay espacio)
    if len(predicciones) > 1 and h > 400:
        start_y = panel_height + 20
        for i, pred in enumerate(predicciones[1:], 1):
            y_pos = start_y + (i * 35)
            if y_pos < h - 50:
                color = obtener_color_confianza(pred['porcentaje'])
                texto = f"{i+1}. {pred['clase']}: {pred['porcentaje']:.1f}%"
                cv2.putText(frame, texto, 
                           (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
    
    # Instrucciones en la parte inferior
    instrucciones = [
        "'q': Salir | 's': Captura | 'c': Intervalo",
        "'t': Etiquetar | 'r': Reentrenar | 'l': Recargar modelo"
    ]
    for i, instruccion in enumerate(instrucciones):
        cv2.putText(frame, instruccion, 
                   (10, h - 60 + (i * 20)), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLORS['text'], 1)
    
    # Borde alrededor del frame
    cv2.rectangle(frame, (0, 0), (w-1, h-1), COLORS['border'], 2)

# ================================
# 5️⃣ Función principal
# ================================
def main():
    """Función principal para reconocimiento en tiempo real."""
    parser = argparse.ArgumentParser(
        description='Reconocimiento en tiempo real de útiles escolares desde la cámara',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Ejemplos de uso:
  python realtime.py
  python realtime.py --camera 1
  python realtime.py --interval 10
  python realtime.py --threshold 0.6
        """
    )
    
    parser.add_argument(
        '--camera',
        type=int,
        default=CAMERA_INDEX,
        help=f'Índice de la cámara a usar (default: {CAMERA_INDEX})'
    )
    
    parser.add_argument(
        '--interval',
        type=int,
        default=PREDICTION_INTERVAL,
        help=f'Intervalo de frames para procesar (default: {PREDICTION_INTERVAL})'
    )
    
    parser.add_argument(
        '--threshold',
        type=float,
        default=CONFIDENCE_THRESHOLD,
        help=f'Umbral mínimo de confianza (default: {CONFIDENCE_THRESHOLD})'
    )
    
    parser.add_argument(
        '--top-k',
        type=int,
        default=3,
        help='Número de top predicciones a mostrar (default: 3)'
    )
    
    args = parser.parse_args()
    
    # Cargar modelo
    model, class_labels, class_names = cargar_modelo()
    
    # Asegurar que existe el directorio de datos
    DATA_DIR.mkdir(exist_ok=True)
    
    # Inicializar cámara
    print(f"\n📹 Iniciando cámara (índice {args.camera})...")
    cap = cv2.VideoCapture(args.camera)
    
    if not cap.isOpened():
        print(f"❌ Error: No se pudo abrir la cámara {args.camera}")
        print("💡 Intenta cambiar el índice con --camera 1 o --camera 2")
        sys.exit(1)
    
    # Configurar resolución (opcional, para mejor rendimiento)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, FPS_TARGET)
    
    print("✅ Cámara iniciada correctamente")
    print("\n" + "="*60)
    print("🎥 RECONOCIMIENTO EN TIEMPO REAL CON APRENDIZAJE ACTIVO")
    print("="*60)
    print("Controles básicos:")
    print("  - 'q': Salir")
    print("  - 's': Guardar captura actual")
    print("  - 'c': Cambiar intervalo de predicción")
    print("\nAprendizaje activo:")
    print("  - 't': Etiquetar imagen (corregir predicción incorrecta)")
    print("  - 'r': Reentrenar modelo con todas las imágenes")
    print("  - 'l': Recargar modelo (después de reentrenar)")
    print("="*60)
    print("💡 Si el modelo se confunde, presiona 't' para etiquetar correctamente")
    print("   y luego 'r' para reentrenar con las nuevas imágenes.")
    print("="*60 + "\n")
    
    # Variables para FPS
    fps_deque = deque(maxlen=30)
    frame_count = 0
    predicciones_actuales = []
    ultimo_tiempo = time.time()
    
    # Contador de capturas
    captura_count = 0
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("❌ Error: No se pudo leer el frame de la cámara")
                break
            
            frame_count += 1
            
            # Calcular FPS
            tiempo_actual = time.time()
            fps = 1.0 / (tiempo_actual - ultimo_tiempo) if ultimo_tiempo else 0
            fps_deque.append(fps)
            fps_promedio = np.mean(fps_deque) if fps_deque else 0
            ultimo_tiempo = tiempo_actual
            
            # Procesar frame cada N frames para mejor rendimiento
            if frame_count % args.interval == 0:
                try:
                    predicciones_actuales = predecir_frame(
                        frame, model, class_labels, top_k=args.top_k
                    )
                except Exception as e:
                    print(f"⚠️ Error en predicción: {e}")
                    predicciones_actuales = []
            
            # Dibujar predicciones y bounding box
            dibujar_predicciones(frame, predicciones_actuales, fps_promedio, mostrar_bbox=True)
            
            # Mostrar frame solo si GUI está disponible
            if GUI_AVAILABLE:
                cv2.imshow('Reconocimiento de Utiles Escolares', frame)
                # Manejar teclas
                key = cv2.waitKey(1) & 0xFF
            else:
                # Modo sin GUI: mostrar información en consola
                if predicciones_actuales and predicciones_actuales[0]['porcentaje'] >= CONFIDENCE_THRESHOLD * 100:
                    pred = predicciones_actuales[0]
                    print(f"\r🎯 {pred['clase'].upper()}: {pred['porcentaje']:.1f}% | FPS: {fps_promedio:.1f} | Presiona Ctrl+C para salir", end='', flush=True)
                else:
                    print(f"\r⏳ Esperando objeto... | FPS: {fps_promedio:.1f} | Presiona Ctrl+C para salir", end='', flush=True)
                # En modo sin GUI, solo se puede salir con Ctrl+C
                key = 0
            
            if key == ord('q'):
                print("\n👋 Saliendo...")
                break
            elif key == ord('s'):
                # Guardar captura
                captura_count += 1
                captura_dir = BASE_DIR / "prueba"
                captura_dir.mkdir(exist_ok=True)
                captura_path = captura_dir / f"captura_{captura_count:04d}.jpg"
                cv2.imwrite(str(captura_path), frame)
                print(f"📸 Captura guardada: {captura_path}")
                if predicciones_actuales:
                    print(f"   Predicción: {predicciones_actuales[0]['clase']} "
                          f"({predicciones_actuales[0]['porcentaje']:.2f}%)")
            elif key == ord('t'):
                # Etiquetar imagen (aprendizaje activo)
                if GUI_AVAILABLE:
                    # Pausar la visualización temporalmente
                    cv2.destroyAllWindows()
                
                etiquetar_imagen(frame, class_names, predicciones_actuales)
                
                if GUI_AVAILABLE:
                    # Recrear la ventana
                    cv2.namedWindow('Reconocimiento de Utiles Escolares', cv2.WINDOW_NORMAL)
            elif key == ord('r'):
                # Reentrenar modelo
                if GUI_AVAILABLE:
                    cv2.destroyAllWindows()
                
                if reentrenar_modelo():
                    # Recargar modelo después del reentrenamiento
                    print("\n🔄 Recargando modelo...")
                    try:
                        model = tf.keras.models.load_model(str(MODEL_PATH))
                        with open(CLASS_INDICES_PATH, "r", encoding='utf-8') as f:
                            class_indices = json.load(f)
                        class_labels = {v: k for k, v in class_indices.items()}
                        class_names = list(class_indices.keys())
                        print("✅ Modelo recargado con éxito!")
                    except Exception as e:
                        print(f"❌ Error al recargar modelo: {e}")
                        print("💡 Reinicia el programa para cargar el nuevo modelo")
                
                if GUI_AVAILABLE:
                    cv2.namedWindow('Reconocimiento de Utiles Escolares', cv2.WINDOW_NORMAL)
            elif key == ord('l'):
                # Recargar modelo sin reentrenar
                print("\n🔄 Recargando modelo...")
                try:
                    model = tf.keras.models.load_model(str(MODEL_PATH))
                    with open(CLASS_INDICES_PATH, "r", encoding='utf-8') as f:
                        class_indices = json.load(f)
                    class_labels = {v: k for k, v in class_indices.items()}
                    class_names = list(class_indices.keys())
                    print("✅ Modelo recargado con éxito!")
                except Exception as e:
                    print(f"❌ Error al recargar modelo: {e}")
            elif key == ord('c'):
                # Cambiar intervalo
                print("\n" + "="*60)
                print("📊 CAMBIAR INTERVALO DE PREDICCIÓN")
                print("="*60)
                print(f"Intervalo actual: {args.interval} (procesa 1 de cada {args.interval} frames)")
                print("\n💡 Guía rápida:")
                print("  - Intervalo 1-3:  Máxima precisión (más lento)")
                print("  - Intervalo 5:    Balance ideal (recomendado)")
                print("  - Intervalo 10+: Más rápido (menos responsivo)")
                print("="*60)
                try:
                    nuevo_intervalo = int(input(f"\n📝 Nuevo intervalo (1-30): "))
                    if 1 <= nuevo_intervalo <= 30:
                        args.interval = nuevo_intervalo
                        print(f"✅ Intervalo cambiado a {args.interval}")
                        print(f"   Ahora procesa 1 de cada {args.interval} frames")
                    else:
                        print("❌ Intervalo inválido (debe estar entre 1 y 30)")
                        print(f"   Manteniendo intervalo actual: {args.interval}")
                except ValueError:
                    print("❌ Entrada inválida. Debe ser un número.")
                    print(f"   Manteniendo intervalo actual: {args.interval}")
    
    except KeyboardInterrupt:
        print("\n\n⚠️ Interrupción del usuario")
    
    finally:
        # Limpiar recursos
        cap.release()
        if GUI_AVAILABLE:
            cv2.destroyAllWindows()
        print("\n✅ Recursos liberados correctamente")
        if fps_deque:
            print(f"📊 FPS promedio: {np.mean(fps_deque):.2f}")

if __name__ == "__main__":
    main()

