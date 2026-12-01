"""
Generador propio de imágenes sintéticas de herramientas (modalidad B).

Clases: martillo, destornillador, alicate, llave_inglesa.
Cada imagen contiene UNA herramienta con variaciones aleatorias de:
  - posición, tamaño (escala) y orientación (rotación)
  - color del objeto y del fondo (las clases NO se distinguen por color)
  - ruido y desenfoque leve
Las imágenes no contienen texto ni etiquetas de la clase.

Uso:
    python generador.py                  # 20 train + 10 test por clase
    python generador.py --train 4 --test 2   # mínimo pedido en la guía
"""
import argparse
import random
import shutil
from pathlib import Path

import cv2
import numpy as np

TAM = 256  # imágenes de 256x256 px
CLASES = ["martillo", "destornillador", "alicate", "llave_inglesa"]


# ---------- Dibujo de cada herramienta sobre una máscara (blanco = objeto) ----------
def dibujar_martillo(m):
    grosor = random.randint(14, 20)
    cv2.rectangle(m, (128 - grosor // 2, 85), (128 + grosor // 2, 232), 255, -1)    # mango
    ancho = random.randint(90, 110)
    cv2.rectangle(m, (128 - ancho // 2, 45), (128 + ancho // 2, 85), 255, -1)       # cabeza
    # uña (lado izquierdo en forma de V)
    pts = np.array([[128 - ancho // 2, 45], [128 - ancho // 2 - 22, 35],
                    [128 - ancho // 2 - 18, 60], [128 - ancho // 2, 70]])
    cv2.fillPoly(m, [pts], 255)


def dibujar_destornillador(m):
    cv2.rectangle(m, (126, 40), (131, 150), 255, -1)                               # vástago delgado
    cv2.rectangle(m, (122, 30), (135, 42), 255, -1)                                # punta
    ancho = random.randint(30, 38)
    cv2.rectangle(m, (128 - ancho // 2, 150), (128 + ancho // 2, 232), 255, -1)    # mango grueso
    cv2.ellipse(m, (128, 232), (ancho // 2, 8), 0, 0, 180, 255, -1)               # mango redondeado


def dibujar_alicate(m):
    abertura = random.randint(22, 36)
    g = random.randint(11, 15)
    piv = (128, 120)
    cv2.line(m, piv, (128 - abertura, 232), 255, g)                                # mango izq.
    cv2.line(m, piv, (128 + abertura, 232), 255, g)                                # mango der.
    mandibula = np.array([[114, 120], [142, 120], [134, 35], [122, 35]])
    cv2.fillPoly(m, [mandibula], 255)                                              # mandíbulas
    cv2.line(m, (128, 118), (128, 40), 0, 2)                                       # separación de mandíbulas
    cv2.circle(m, piv, 12, 255, -1)                                                # perno
    cv2.circle(m, piv, 4, 0, -1)


def dibujar_llave_inglesa(m):
    cv2.rectangle(m, (118, 80), (138, 205), 255, -1)                               # cuerpo
    cv2.circle(m, (128, 62), 34, 255, -1)                                          # cabeza abierta
    cv2.rectangle(m, (116, 20), (140, 62), 0, -1)                                  # boca (corte)
    cv2.circle(m, (128, 212), 20, 255, -1)                                         # anillo inferior
    cv2.circle(m, (128, 212), 9, 0, -1)                                            # agujero del anillo


DIBUJOS = {
    "martillo": dibujar_martillo,
    "destornillador": dibujar_destornillador,
    "alicate": dibujar_alicate,
    "llave_inglesa": dibujar_llave_inglesa,
}


def generar_imagen(clase):
    # 1) Forma base en una máscara
    mascara = np.zeros((TAM, TAM), np.uint8)
    DIBUJOS[clase](mascara)

    # 2) Transformación aleatoria: rotación, escala y traslación
    angulo = random.uniform(-35, 35)
    escala = random.uniform(0.70, 1.05)
    M = cv2.getRotationMatrix2D((TAM / 2, TAM / 2), angulo, escala)
    M[0, 2] += random.uniform(-25, 25)
    M[1, 2] += random.uniform(-20, 20)
    mascara = cv2.warpAffine(mascara, M, (TAM, TAM))

    # 3) Fondo claro con gradiente y color variable
    base = np.array([random.randint(170, 245) for _ in range(3)], np.float32)
    grad = np.linspace(-20, 20, TAM, dtype=np.float32)
    fondo = np.ones((TAM, TAM, 3), np.float32) * base
    fondo += (grad[None, :, None] if random.random() < 0.5 else grad[:, None, None])

    # 4) Objeto con color oscuro aleatorio
    color = np.array([random.randint(20, 120) for _ in range(3)], np.float32)
    alfa = (cv2.GaussianBlur(mascara, (3, 3), 0).astype(np.float32) / 255.0)[..., None]
    img = fondo * (1 - alfa) + color * alfa

    # 5) Ruido y desenfoque leve
    img += np.random.normal(0, random.uniform(3, 9), img.shape)
    img = np.clip(img, 0, 255).astype(np.uint8)
    if random.random() < 0.4:
        img = cv2.GaussianBlur(img, (3, 3), 0)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=int, default=20, help="imágenes de entrenamiento por clase")
    ap.add_argument("--test", type=int, default=10, help="imágenes de prueba por clase")
    ap.add_argument("--semilla", type=int, default=42)
    ap.add_argument("--salida", default="dataset")
    args = ap.parse_args()

    random.seed(args.semilla)
    np.random.seed(args.semilla)

    salida = Path(args.salida)
    if salida.exists():
        shutil.rmtree(salida)

    for clase in CLASES:
        for particion, n in (("train", args.train), ("test", args.test)):
            carpeta = salida / particion / clase
            carpeta.mkdir(parents=True, exist_ok=True)
            for i in range(n):
                cv2.imwrite(str(carpeta / f"{clase}_{particion}_{i:03d}.png"), generar_imagen(clase))
        print(f"{clase:15s} train={args.train}  test={args.test}")
    print(f"Dataset generado en: {salida.resolve()}")


if __name__ == "__main__":
    main()
