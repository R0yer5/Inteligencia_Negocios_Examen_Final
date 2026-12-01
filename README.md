# Inventario inteligente de herramientas de mantenimiento

Examen final – Inteligencia de Negocios. Prototipo de clasificación de objetos en imágenes con **OpenCV + HOG + SVM**.

## 1. Problema y propósito

El almacén de mantenimiento presta herramientas a los técnicos y hoy registra a mano lo que sale y lo que vuelve. El conteo manual es lento y se equivoca, así que se pierden herramientas y no se sabe cuáles faltan.

**Propósito:** fotografiar cada herramienta al devolverla y que el sistema identifique **qué tipo de herramienta es**. Con las predicciones se obtiene:
- el inventario devuelto por tipo (cuántos martillos, destornilladores, etc.);
- la comparación con lo prestado, para detectar faltantes;
- un registro automático en lugar del manual.

## 2. Clases (4)

| Clase | Rasgo visual que la distingue |
|---|---|
| `martillo` | Mango recto y cabeza transversal en forma de "T", con uña |
| `destornillador` | Mango grueso y vástago largo y delgado |
| `alicate` | Dos mangos en "V" unidos por un perno, con mandíbulas en punta |
| `llave_inglesa` | Cuerpo recto, boca abierta en un extremo y anillo en el otro |

Las clases se diferencian por la **forma**. El color del objeto y del fondo se genera al azar y no sirve para distinguirlas.

## 3. Obtención de imágenes: generador propio (modalidad B)

[generador.py](generador.py) dibuja cada herramienta con OpenCV y le aplica variaciones aleatorias:
- **posición** (traslación ±25 px), **tamaño** (escala 0.70–1.05) y **orientación** (rotación ±35°);
- **apariencia**: color del objeto, color y gradiente del fondo, ruido gaussiano y desenfoque leve;
- variaciones propias de cada clase (ancho de la cabeza del martillo, abertura del alicate, grosor del mango).

Las imágenes no contienen texto ni etiquetas de la clase.

## 4. Dataset

30 imágenes por clase, 120 en total (el mínimo pedido es 6 por clase):

| Clase | Train | Test |
|---|---|---|
| alicate | 20 | 10 |
| destornillador | 20 | 10 |
| llave_inglesa | 20 | 10 |
| martillo | 20 | 10 |
| **Total** | **80** | **40** |

```text
dataset/
├── train/{alicate, destornillador, llave_inglesa, martillo}/
└── test/ {alicate, destornillador, llave_inglesa, martillo}/
```

El nombre de cada carpeta es la etiqueta. Cada imagen se genera por separado, así que no hay imágenes repetidas entre train y test. `preparar_dataset.py` lo comprueba: 0 duplicados exactos.

## 5. Flujo de procesamiento y modelo

| Paso | Archivo | Qué hace |
|---|---|---|
| 1 | [generador.py](generador.py) | Genera el dataset |
| 2 | [preparar_dataset.py](preparar_dataset.py) | Lee y valida cada imagen con `cv2.imread`, cuenta por clase y partición, detecta duplicados e inválidas |
| 3 | [procesamiento.py](procesamiento.py) | Preprocesamiento y extracción HOG (lo usan el entrenamiento y la predicción) |
| 4 | [entrenar_modelo.py](entrenar_modelo.py) | Entrena el SVM y guarda `modelo/modelo_herramientas.joblib` |
| 5 | [predecir.py](predecir.py) | Clasifica las imágenes de test, calcula accuracy y matriz de confusión, y también clasifica una imagen suelta |

**Preprocesamiento con OpenCV** ([procesamiento.py](procesamiento.py)):
1. Conversión a **escala de grises**.
2. **Segmentación**: desenfoque gaussiano, umbral de **Otsu** y apertura morfológica. Se conserva el contorno más grande, que es la herramienta.
3. **Alineación**: con los momentos de la silueta se calcula el eje principal y se rota para dejarlo vertical.
4. **Recorte** del objeto, relleno a cuadrado y **redimensionamiento a 128×128**.

**Características:** HOG con ventana 128×128, bloques 16×16, paso 8, celdas 8×8 y 9 orientaciones. Da **8100 valores por imagen**.

**Clasificador:** `StandardScaler` + `SVC(kernel="rbf", C=10)`. En el entrenamiento final se agregan copias volteadas (vertical y horizontal) de cada imagen, porque la alineación puede dejar la herramienta "de cabeza".

### ¿Por qué se añadió segmentación y alineación?
La primera versión aplicaba HOG directamente sobre la imagen en gris y obtuvo **62.5%** de accuracy en test. HOG describe bordes **según su posición y ángulo**, y con solo 80 imágenes el modelo no llega a aprender todas las rotaciones y posiciones posibles. Normalizar posición, escala y orientación antes de calcular HOG subió el resultado a **95%**.

## 6. Resultados (dataset/test, 40 imágenes)

- Accuracy por validación cruzada de 5 folds en train: **0.863 ± 0.073**
- **Accuracy en test: 0.95 (38/40)**

Matriz de confusión (filas = clase real, columnas = predicción):

| | alicate | destornillador | llave_inglesa | martillo |
|---|---|---|---|---|
| **alicate** | 9 | 0 | 0 | 1 |
| **destornillador** | 0 | 9 | 0 | 1 |
| **llave_inglesa** | 0 | 0 | 10 | 0 |
| **martillo** | 0 | 0 | 0 | 10 |

Evidencias en [resultados/](resultados/): `reporte_test.txt` (predicción por imagen), `matriz_confusion.png`, `reporte_dataset.txt`, `reporte_entrenamiento.txt`, `muestra_dataset.png`, `preprocesamiento.png` y `errores_test.png`.

### Interpretación
- La **llave inglesa** se reconoce siempre (10/10). La boca abierta y el anillo son rasgos únicos.
- Los dos errores se predijeron como **martillo**:
  - un **alicate** con los mangos casi cerrados: su silueta se parece a una "T", como el martillo;
  - un **destornillador** grueso: tiene la misma estructura de bloque grueso y barra delgada que el martillo.
  
  Se ven en `resultados/errores_test.png`.
- **Limitaciones:**
  - El dataset es pequeño y sintético.
  - La segmentación con Otsu supone un objeto **más oscuro que el fondo** y **un solo objeto** por imagen.
  - Con fotos reales, sombras o fondos con textura, el resultado puede empeorar.

  Este 95% vale para este prototipo y no garantiza que funcione en cualquier condición real.

## 7. Cómo ejecutar

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt

python generador.py             # 1. genera dataset/ (20 train + 10 test por clase)
python preparar_dataset.py      # 2. valida y muestra la distribución
python entrenar_modelo.py       # 3. entrena y guarda el modelo
python predecir.py              # 4. evalúa todo el test: predicciones, accuracy, matriz
python predecir.py dataset/test/martillo/martillo_test_000.png   # clasifica una imagen
```

> Se requiere **OpenCV 4.x** (`opencv-python<5`): OpenCV 5 ya no incluye `cv2.HOGDescriptor`.
