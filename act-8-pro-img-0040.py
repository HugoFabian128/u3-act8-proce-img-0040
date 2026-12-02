# ==============================================================================
# Nombre: Hugo Fabian
# Número de control: 0040
# Actividad: UIII Ac8 Preprocesamiento de Imágenes Faciales con OpenCV (Platón)
# ==============================================================================

import cv2
import numpy as np
import math
import os
import urllib.request

# Nombre del archivo para procesar
RUTA_IMAGEN = 'platon.png'
AUTOR_TEXTO = "Hugo Fabian - 0040"

def mostrar_ventana(titulo_etapa, imagen):
    """Dibuja la firma del alumno sobre una copia de la imagen y muestra la ventana."""
    img_vista = imagen.copy()
    
    # Si la imagen es en escala de grises (2D), convertirla a BGR temporalmente para que el texto sea visible
    if len(img_vista.shape) == 2:
        img_vista = cv2.cvtColor(img_vista, cv2.COLOR_GRAY2BGR)
    elif img_vista.dtype != np.uint8:
        # Asegurar formato uint8 para visualizar correctamente
        img_vista = cv2.normalize(img_vista, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    # Ajustar escala de fuente según el ancho de la imagen (útil para recortes pequeños de 224x224)
    ancho = img_vista.shape[1]
    escala_fuente = 0.45 if ancho <= 300 else 0.7
    grosor = 1 if ancho <= 300 else 2
    posicion = (10, 25) if ancho <= 300 else (15, 35)

    # Borde negro (sombra) para garantizar legibilidad sobre fondos claros como el mármol
    cv2.putText(img_vista, AUTOR_TEXTO, posicion, cv2.FONT_HERSHEY_SIMPLEX, 
                escala_fuente, (0, 0, 0), grosor + 2, cv2.LINE_AA)
    # Texto principal en verde brillante
    cv2.putText(img_vista, AUTOR_TEXTO, posicion, cv2.FONT_HERSHEY_SIMPLEX, 
                escala_fuente, (0, 255, 0), grosor, cv2.LINE_AA)

    titulo_completo = f"{titulo_etapa} | {AUTOR_TEXTO}"
    cv2.imshow(titulo_completo, img_vista)
    cv2.waitKey(0) # ------------------------------------------------------------------------------
# 0. DESCARGA AUTOMÁTICA DE LA IMAGEN DE PRUEBA (Por si no existe en la carpeta)
# ------------------------------------------------------------------------------
if not os.path.exists(RUTA_IMAGEN):
    print(f"Buscando '{RUTA_IMAGEN}' en la carpeta actual...")
    url = "https://upload.wikimedia.org/wikipedia/commons/8/88/Plato_Silanion_Musei_Capitolini_MC1377.jpg"
    try:
        print(f"No se encontró '{RUTA_IMAGEN}'. Descargando imagen de prueba desde: {url}")
        urllib.request.urlretrieve(url, RUTA_IMAGEN)
        print("¡Descarga completada con éxito!")
    except Exception as e:
        print(f"Error al intentar descargar la imagen: {e}")
        print(f"Asegúrate de colocar manualmente una imagen con el nombre '{RUTA_IMAGEN}' en esta carpeta.")
# ------------------------------------------------------------------------------
# 1. CARGA DE IMÁGENES Y AISLAMIENTO DE LOS 3 CANALES (B, G, R)
# ------------------------------------------------------------------------------
img_color = cv2.imread(RUTA_IMAGEN, cv2.IMREAD_COLOR)

if img_color is None:
    raise FileNotFoundError(f"No se pudo cargar la imagen en '{RUTA_IMAGEN}'. Verifica la ruta.")

# Redimensionado inicial si es una imagen gigante para evitar que se desborde la pantalla
max_dimension = 800
height, width = img_color.shape[:2]
if max(height, width) > max_dimension:
    scaling_factor = max_dimension / max(height, width)
    img_color = cv2.resize(img_color, (int(width * scaling_factor), int(height * scaling_factor)), interpolation=cv2.INTER_AREA)

print("Dimensiones de la imagen de Platón (alto, ancho, canales):", img_color.shape)
mostrar_ventana('1. Imagen Original a Color', img_color)

# En OpenCV el orden de canales es BGR: índice 0 = Azul, índice 1 = Verde, índice 2 = Rojo

# 1A. Aislar el canal Azul (Blue)
canal_azul = img_color.copy()
canal_azul[:, :, 1] = 0  # Anular canal Verde
canal_azul[:, :, 2] = 0  # Anular canal Rojo
mostrar_ventana('2A. Canal Azul (B) Aislado', canal_azul)

# 1B. Aislar el canal Verde (Green)
canal_verde = img_color.copy()
canal_verde[:, :, 0] = 0  # Anular canal Azul
canal_verde[:, :, 2] = 0  # Anular canal Rojo
mostrar_ventana('2B. Canal Verde (G) Aislado', canal_verde)

# 1C. Aislar el canal Rojo (Red)
canal_rojo = img_color.copy()
canal_rojo[:, :, 0] = 0  # Anular canal Azul
canal_rojo[:, :, 1] = 0  # Anular canal Verde
mostrar_ventana('2C. Canal Rojo (R) Aislado', canal_rojo)
# ------------------------------------------------------------------------------
# 2. VERSIÓN EN ESCALA DE GRISES
# ------------------------------------------------------------------------------
img_gray = cv2.cvtColor(img_color, cv2.COLOR_BGR2GRAY)
print("Dimensiones en escala de grises (alto, ancho):", img_gray.shape)
mostrar_ventana('3. Escala de Grises', img_gray)
# ------------------------------------------------------------------------------
# 3. DETECCIÓN DE ROSTRO Y OJOS (CLASIFICADORES EN CASCADA HAAR)
# ------------------------------------------------------------------------------
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
eyes_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')

faces_detected = face_cascade.detectMultiScale(img_gray, scaleFactor=1.1, minNeighbors=4, minSize=(60, 60))

img_deteccion = img_color.copy()
eyes = []

if len(faces_detected) > 0:
    (x, y, w, h) = faces_detected[0]
    cv2.rectangle(img_deteccion, (x, y), (x + w, y + h), (0, 255, 0), 2)

    roi_gray = img_gray[y:y+h, x:x+w]
    eyes = eyes_cascade.detectMultiScale(roi_gray, scaleFactor=1.05, minNeighbors=3)

    for (ex, ey, ew, eh) in eyes:
        cv2.rectangle(img_deteccion, (x + ex, y + ey), (x + ex + ew, y + ey + eh), (255, 255, 255), 2)

    mostrar_ventana('4. Deteccion de Rostro y Ojos', img_deteccion)
else:
    print("No se detectó ningún rostro. Intenta usar otra foto de Platón más frontal.")
# ------------------------------------------------------------------------------
# 4. ENDEREZAR UNA IMAGEN (ALINEACIÓN POR ÁNGULO DE OJOS)
# ------------------------------------------------------------------------------
img_rotated = img_color.copy()

if len(eyes) >= 2:
    ojos_ordenados = sorted(eyes[:2], key=lambda e: e[0])
    ojo_izq, ojo_der = ojos_ordenados[0], ojos_ordenados[1]

    centro_izq = (ojo_izq[0] + ojo_izq[2] // 2, ojo_izq[1] + ojo_izq[3] // 2)
    centro_der = (ojo_der[0] + ojo_der[2] // 2, ojo_der[1] + ojo_der[3] // 2)

    delta_x = centro_der[0] - centro_izq[0]
    delta_y = centro_der[1] - centro_izq[1]
    angle = math.degrees(math.atan2(delta_y, delta_x))

    rows, cols = img_color.shape[:2]
    M = cv2.getRotationMatrix2D((cols / 2, rows / 2), angle, 1)
    img_rotated = cv2.warpAffine(img_color, M, (cols, rows))

    mostrar_ventana('5. Imagen Enderezada', img_rotated)
else:
    print("No se detectaron 2 ojos en el busto/rostro de Platón. Se omitió la alineación por ángulo.")
# ------------------------------------------------------------------------------
# 5. RECORTE DE LA CARA (CON PADDING)
# ------------------------------------------------------------------------------
img_rotated_gray = cv2.cvtColor(img_rotated, cv2.COLOR_BGR2GRAY)
faces_rotated = face_cascade.detectMultiScale(img_rotated_gray, scaleFactor=1.1, minNeighbors=4)

if len(faces_rotated) > 0:
    (x, y, w, h) = faces_rotated[0]
    p = 30

    y1 = max(0, y - p)
    y2 = min(img_rotated.shape[0], y + h + p)
    x1 = max(0, x - p)
    x2 = min(img_rotated.shape[1], x + w + p)

    img_cropped = img_rotated[y1:y2, x1:x2]
    cv2.imwrite('crop.jpg', img_cropped)
    mostrar_ventana('6. Rostro Recortado', img_cropped)
else:
    if len(faces_detected) > 0:
        (x, y, w, h) = faces_detected[0]
        img_cropped = img_color[y:y+h, x:x+w]
        mostrar_ventana('6. Rostro Recortado (Original)', img_cropped)
    else:
        img_cropped = img_color
# ------------------------------------------------------------------------------
# 6. REDIMENSIONAMIENTO DE IMÁGENES
# ------------------------------------------------------------------------------
TAMANO_OBJETIVO = (224, 224)

img_resized_linear = cv2.resize(img_cropped, TAMANO_OBJETIVO, interpolation=cv2.INTER_LINEAR)
img_resized_area = cv2.resize(img_cropped, TAMANO_OBJETIVO, interpolation=cv2.INTER_AREA)

mostrar_ventana('7. Redimensionado (INTER_LINEAR)', img_resized_linear)

# ------------------------------------------------------------------------------
# 7. NORMALIZACIÓN
# ------------------------------------------------------------------------------
norm_img = np.zeros(TAMANO_OBJETIVO)
norm_img = cv2.normalize(img_resized_linear, norm_img, 0, 255, cv2.NORM_MINMAX)
mostrar_ventana('8. Normalizacion Visual (MINMAX)', norm_img)

# Normalización estadística por canal (media 0, desviación estándar 1) para CNN
img_float = img_resized_linear.astype(np.float32)
mean = np.mean(img_float, axis=(0, 1), keepdims=True)
std = np.std(img_float, axis=(0, 1), keepdims=True)
img_cnn_ready = (img_float - mean) / (std + 1e-7)

print("Forma final del tensor listo para la Red Neuronal:", img_cnn_ready.shape)
print("Media por canal tras estandarización de Platón:", np.mean(img_cnn_ready, axis=(0, 1)))

cv2.destroyAllWindows()

# ==============================================================================
# Nombre: Hugo Fabian
# Número de control: 0040
# ==============================================================================