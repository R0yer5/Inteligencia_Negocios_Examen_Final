"""
Carga el modelo entrenado y clasifica imágenes.

Uso:
    python predecir.py                    # evalúa todo dataset/test (accuracy + matriz de confusión)
    python predecir.py ruta/imagen.png    # clasifica una imagen individual
"""
import sys
from collections import Counter
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             classification_report, confusion_matrix)

from procesamiento import cargar_particion, extraer_hog, leer_imagen, preprocesar

MODELO = Path("modelo") / "modelo_herramientas.joblib"
RESULTADOS = Path("resultados")


def predecir_una(modelo, ruta):
    img = leer_imagen(ruta)
    if img is None:
        print(f"No se pudo leer la imagen: {ruta}")
        return
    pred = modelo.predict([extraer_hog(preprocesar(img))])[0]
    print(f"{ruta} -> {pred}")


def evaluar_test(modelo, clases):
    X, y, rutas, _ = cargar_particion("dataset", "test")
    pred = modelo.predict(X)
    RESULTADOS.mkdir(exist_ok=True)

    lineas = ["PREDICCIONES SOBRE dataset/test", "=" * 60]
    for r, real, p in zip(rutas, y, pred):
        marca = "OK " if real == p else "ERR"
        lineas.append(f"[{marca}] {r.name:35s} real={real:15s} pred={p}")

    acc = accuracy_score(y, pred)
    cm = confusion_matrix(y, pred, labels=clases)
    lineas += ["", f"Accuracy: {acc:.3f}  ({(y == pred).sum()}/{len(y)})", "",
               "Matriz de confusión (filas = real, columnas = predicción):",
               " " * 16 + " ".join(f"{c[:12]:>12s}" for c in clases)]
    for c, fila in zip(clases, cm):
        lineas.append(f"{c:16s}" + " ".join(f"{v:12d}" for v in fila))
    lineas += ["", classification_report(y, pred, labels=clases, zero_division=0)]

    # Resumen de negocio: inventario detectado
    lineas += ["Inventario detectado por el modelo:"]
    for c, n in sorted(Counter(pred).items()):
        lineas.append(f"  {c:15s}: {n}")

    texto = "\n".join(lineas)
    print(texto)
    (RESULTADOS / "reporte_test.txt").write_text(texto, encoding="utf-8")

    ConfusionMatrixDisplay(cm, display_labels=clases).plot(cmap="Blues", xticks_rotation=30)
    plt.title(f"Matriz de confusión - test (accuracy {acc:.2f})")
    plt.tight_layout()
    plt.savefig(RESULTADOS / "matriz_confusion.png", dpi=120)
    print(f"\nEvidencias guardadas en {RESULTADOS}/reporte_test.txt y matriz_confusion.png")


def main():
    datos = joblib.load(MODELO)
    modelo, clases = datos["modelo"], datos["clases"]
    if len(sys.argv) > 1:
        for ruta in sys.argv[1:]:
            predecir_una(modelo, ruta)
    else:
        evaluar_test(modelo, clases)


if __name__ == "__main__":
    main()
