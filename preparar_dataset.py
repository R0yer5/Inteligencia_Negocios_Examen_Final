"""
Lee y valida todas las imágenes del dataset con OpenCV y muestra la
distribución por clase y partición (train / test).

Uso:  python preparar_dataset.py
"""
import hashlib
from pathlib import Path

from procesamiento import EXTENSIONES, leer_imagen

DATASET = Path("dataset")


def main():
    clases_por_particion = {}
    hashes = {}
    total_invalidas = 0

    print(f"{'Clase':15s} {'Train':>6s} {'Test':>6s} {'Total':>6s}")
    print("-" * 36)
    conteo = {}
    for particion in ("train", "test"):
        clases = sorted(p.name for p in (DATASET / particion).iterdir() if p.is_dir())
        clases_por_particion[particion] = clases
        for clase in clases:
            n = 0
            for ruta in (DATASET / particion / clase).iterdir():
                if ruta.suffix.lower() not in EXTENSIONES:
                    continue
                img = leer_imagen(ruta)
                if img is None:
                    print(f"  [INVALIDA] {ruta}")
                    total_invalidas += 1
                    continue
                h = hashlib.md5(img.tobytes()).hexdigest()
                hashes.setdefault(h, []).append(ruta)
                n += 1
            conteo.setdefault(clase, {})[particion] = n

    for clase, c in conteo.items():
        tr, te = c.get("train", 0), c.get("test", 0)
        print(f"{clase:15s} {tr:6d} {te:6d} {tr + te:6d}")
    print("-" * 36)
    tr = sum(c.get("train", 0) for c in conteo.values())
    te = sum(c.get("test", 0) for c in conteo.values())
    print(f"{'TOTAL':15s} {tr:6d} {te:6d} {tr + te:6d}")

    # Validaciones pedidas por la guía
    print("\nValidaciones:")
    print(f"  Mismas clases en train y test: {clases_por_particion['train'] == clases_por_particion['test']}")
    print(f"  Número de clases = 4: {len(conteo) == 4}")
    print(f"  Mínimo 4 train y 2 test por clase: "
          f"{all(c.get('train', 0) >= 4 and c.get('test', 0) >= 2 for c in conteo.values())}")
    duplicados = [r for r in hashes.values() if len(r) > 1]
    print(f"  Imágenes duplicadas exactas: {len(duplicados)}")
    print(f"  Imágenes inválidas: {total_invalidas}")


if __name__ == "__main__":
    main()
