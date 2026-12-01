"""Funciones comunes de lectura, preprocesamiento y extracción HOG con OpenCV."""
import math
from pathlib import Path

import cv2
import numpy as np

TAM_HOG = (128, 128)          # tamaño al que se redimensiona cada imagen
EXTENSIONES = {".png", ".jpg", ".jpeg", ".bmp"}

# HOG: ventana 128x128, bloques 16x16, desplazamiento 8, celdas 8x8, 9 orientaciones
HOG = cv2.HOGDescriptor(TAM_HOG, (16, 16), (8, 8), (8, 8), 9)


def leer_imagen(ruta):
    """Lee la imagen con OpenCV y valida que no esté vacía o dañada."""
    img = cv2.imread(str(ruta))
    if img is None or img.size == 0:
        return None
    return img


def segmentar(gris):
    """Separa el objeto (oscuro) del fondo (claro) con umbral de Otsu
    y se queda con el contorno más grande."""
    suave = cv2.GaussianBlur(gris, (5, 5), 0)
    _, binaria = cv2.threshold(suave, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    binaria = cv2.morphologyEx(binaria, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    contornos, _ = cv2.findContours(binaria, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contornos:
        return None
    mascara = np.zeros_like(binaria)
    cv2.drawContours(mascara, [max(contornos, key=cv2.contourArea)], -1, 255, -1)
    return mascara


def preprocesar(img):
    """1) gris  2) segmentar  3) alinear el eje largo en vertical
    4) recortar el objeto  5) cuadrar y redimensionar a 128x128."""
    gris = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    mascara = segmentar(gris)
    if mascara is None:                       # sin objeto detectado: usar imagen completa
        return cv2.resize(gris, TAM_HOG)

    # Orientación del eje principal a partir de los momentos de la máscara
    m = cv2.moments(mascara, binaryImage=True)
    angulo = 0.5 * math.degrees(math.atan2(2 * m["mu11"], m["mu20"] - m["mu02"]))
    centro = (m["m10"] / m["m00"], m["m01"] / m["m00"])
    h, w = gris.shape
    lado = int(math.hypot(h, w))              # lienzo amplio para no cortar al rotar
    R = cv2.getRotationMatrix2D(centro, angulo - 90, 1.0)
    R[0, 2] += lado / 2 - centro[0]
    R[1, 2] += lado / 2 - centro[1]
    mascara = cv2.warpAffine(mascara, R, (lado, lado))

    # Recorte del objeto y relleno a cuadrado
    x, y, bw, bh = cv2.boundingRect(mascara)
    objeto = mascara[y:y + bh, x:x + bw]
    t = max(bw, bh) + 10
    cuadro = np.zeros((t, t), np.uint8)
    oy, ox = (t - bh) // 2, (t - bw) // 2
    cuadro[oy:oy + bh, ox:ox + bw] = objeto
    return cv2.resize(cuadro, TAM_HOG, interpolation=cv2.INTER_AREA)


def extraer_hog(img_prep):
    return HOG.compute(img_prep).flatten()


def variantes(img_prep):
    """Aumento de datos para entrenamiento: la alineación deja el objeto
    'arriba' o 'abajo' y 'izquierda' o 'derecha', así que se agregan esas variantes."""
    return [img_prep, cv2.flip(img_prep, 0), cv2.flip(img_prep, 1), cv2.flip(img_prep, -1)]


def cargar_particion(raiz, particion, aumentar=False):
    """Recorre dataset/<particion>/<clase>/ ; el nombre de la carpeta es la etiqueta.
    Devuelve (X, y, rutas, invalidas)."""
    X, y, rutas, invalidas = [], [], [], []
    base = Path(raiz) / particion
    for carpeta in sorted(p for p in base.iterdir() if p.is_dir()):
        for ruta in sorted(carpeta.iterdir()):
            if ruta.suffix.lower() not in EXTENSIONES:
                continue
            img = leer_imagen(ruta)
            if img is None:
                invalidas.append(ruta)
                continue
            prep = preprocesar(img)
            for v in (variantes(prep) if aumentar else [prep]):
                X.append(extraer_hog(v))
                y.append(carpeta.name)
                rutas.append(ruta)
    return np.array(X, np.float32), np.array(y), rutas, invalidas
