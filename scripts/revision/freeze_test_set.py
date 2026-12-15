"""Congela el conjunto de prueba (Frontiers R1.16): registra la huella SHA-256 del archivo y la fecha.

Uso:  python scripts/revision/freeze_test_set.py anotacion/consultas_test_final.xlsx
Añade una línea a anotacion/CONGELADO.txt. Antes de cada evaluación, el script de evaluación debe comprobar que la
huella del archivo coincide con la registrada; si no coincide, el conjunto fue modificado después de congelarlo.
"""
import hashlib
import sys
from datetime import datetime
from pathlib import Path

p = Path(sys.argv[1])
h = hashlib.sha256(p.read_bytes()).hexdigest()
log = Path("anotacion/CONGELADO.txt")
line = f"{datetime.now().isoformat(timespec='seconds')}  {h}  {p.as_posix()}  ({p.stat().st_size} bytes)\n"
with log.open("a", encoding="utf-8") as f:
    f.write(line)
print(line, end="")
print("Registrado en", log, "— cite esta huella en la Sección V-A y no modifique el archivo.")
