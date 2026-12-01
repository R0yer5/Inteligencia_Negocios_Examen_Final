"""
Entrena un clasificador HOG + SVM con las imágenes de dataset/train
y lo guarda en modelo/modelo_herramientas.joblib.

Uso:  python entrenar_modelo.py
"""
from pathlib import Path

import joblib
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from procesamiento import cargar_particion

DATASET = "dataset"
SALIDA = Path("modelo") / "modelo_herramientas.joblib"


def main():
    X, y, rutas, invalidas = cargar_particion(DATASET, "train")
    print(f"Imágenes de entrenamiento: {len(y)}  (inválidas descartadas: {len(invalidas)})")
    print(f"Vector HOG por imagen: {X.shape[1]} características")

    # Escalado + SVM con kernel RBF
    modelo = make_pipeline(StandardScaler(), SVC(kernel="rbf", C=10, gamma="scale"))

    # Validación cruzada (5 folds) solo sobre train y SIN aumento, para no mezclar
    # variantes volteadas de una misma imagen entre folds
    cv = cross_val_score(modelo, X, y, cv=5)
    print(f"Accuracy validación cruzada (train): {cv.mean():.3f} ± {cv.std():.3f}")

    # Entrenamiento final con aumento de datos (volteos) -> 4 vectores por imagen
    X_aug, y_aug, _, _ = cargar_particion(DATASET, "train", aumentar=True)
    print(f"Vectores tras aumento de datos: {len(y_aug)}")
    modelo.fit(X_aug, y_aug)
    SALIDA.parent.mkdir(exist_ok=True)
    joblib.dump({"modelo": modelo, "clases": sorted(set(y))}, SALIDA)
    print(f"Modelo guardado en: {SALIDA}")


if __name__ == "__main__":
    main()
