from flask import Flask, request, jsonify
import sqlite3

app = Flask(__name__)

def conectar():
    conexion = sqlite3.connect("universidad.db")
    conexion.row_factory = sqlite3.Row
    return conexion

def inicializar():
    with conectar() as db:
        db.execute("""
        CREATE TABLE IF NOT EXISTS estudiantes (
            id INTEGER PRIMARY KEY,
            nombre TEXT,
            nota INTEGER
        )
        """)
        db.executemany(
            "INSERT OR IGNORE INTO estudiantes VALUES (?, ?, ?)",
            [
                (1001, "Juan Perez", 17),
                (1002, "Maria Lopez", 19),
                (1003, "Ana Torres", 16)
            ]
        )

@app.route("/notas")
def consultar_notas():
    # Identidad simulada de una sesion autenticada.
    usuario_actual = 1001
    
    estudiante_id = request.args.get("id", "")
    
    # Control 1: Validación de formato (Evita inyección y errores)
    if not estudiante_id.isdigit():
        return jsonify({"error": "Identificador invalido"}), 400
        
    # Control 2: Autorización (Evita que veas notas de otros)
    if int(estudiante_id) != usuario_actual:
        return jsonify({"error": "Acceso denegado"}), 403
        
    with conectar() as db:
        # Control 3: Consulta parametrizada con '?' (Evita inyección SQL)
        filas = db.execute(
            "SELECT id, nombre, nota FROM estudiantes WHERE id = ?",
            (usuario_actual,)
        ).fetchall()
        return jsonify([dict(f) for f in filas])

    if __name__ == "__main__":
        app.run(debug=True)
