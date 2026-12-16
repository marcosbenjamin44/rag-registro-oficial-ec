"""Aplica la adjudicación de los abogados (anotacion/recibido/revisar_A?.xlsx) a las consultas restauradas.

Entrada : anotacion/recibido/restaurado/consultas_A?.xlsx  (salida de fix_encoding_received.py)
          anotacion/recibido/revisar_A?.xlsx              (columna «corrección» llenada por cada abogado)
Salida  : anotacion/recibido/adjudicado/consultas_A?.xlsx y adjudicacion.csv (antes/después de cada campo)
Luego   : python scripts/revision/build_lawyer_kit.py merge anotacion/recibido/adjudicado/consultas_A1.xlsx \
              anotacion/recibido/adjudicado/consultas_A2.xlsx

La corrección de cada abogado es texto libre copiado del PDF; aquí se traduce a campos (respuesta esperada,
palabras clave, instrumento, pregunta). Cada palabra clave nueva se comprobó en el texto del corpus en la
edición citada (salvo «321» en A2-21, que el OCR del corpus perdió; consta en el PDF según el abogado).
"""
import csv
import sys
from pathlib import Path

import openpyxl

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "anotacion/recibido/restaurado"
DST = ROOT / "anotacion/recibido/adjudicado"
COL = {"pregunta": 3, "respuesta": 7, "claves": 8, "instrumento": 9, "notas": 10}  # 1-based

FIX = {
    "A1-19": dict(
        respuesta="El Acuerdo Nro. MCYP-MCYP-2022-0076-A aprueba el estatuto y otorga personalidad jurídica a la "
                  "«Asociación de Discjockeys y Animadores de Durán», domiciliada en el cantón Durán, provincia del Guayas.",
        claves="MCYP-MCYP-2022-0076-A;Asociación de Discjockeys y Animadores de Durán;Durán;Guayas"),
    "A1-22": dict(
        respuesta="El Acuerdo Nro. MCYP-MCYP-2023-0141-A aprueba el estatuto y otorga personalidad jurídica a la "
                  "«Fundación AcercArte», domiciliada en el cantón Guayaquil, provincia del Guayas.",
        claves="MCYP-MCYP-2023-0141-A;Fundación AcercArte;Guayaquil;Guayas"),
    "A2-11": dict(
        respuesta="Lo emitió el Ministerio de Inclusión Económica y Social: Acuerdo Ministerial Nro. MIES-2023-006, "
                  "suscrito por el Ministro Mgs. Esteban Remigio Bernal Bernal.",
        claves="Inclusión Económica y Social;MIES-2023-006;Esteban Remigio Bernal Bernal",
        instrumento="Acuerdo Ministerial Nro. MIES-2023-006"),
    "A2-19": dict(
        respuesta="Es el Acuerdo Ministerial Nro. MAATE-2023-040, emitido por el Ministro del Ambiente, Agua y "
                  "Transición Ecológica, Ab. José Antonio Dávalos Hernández.",
        claves="MAATE-2023-040;José Antonio Dávalos Hernández;Ambiente, Agua y Transición Ecológica",
        instrumento="Acuerdo Ministerial Nro. MAATE-2023-040"),
    "A2-21": dict(
        respuesta="Consta el Acuerdo Ministerial N° 321, emitido por el Ministro de Defensa Nacional, "
                  "General de División (S.P.) Luis Lara Jaramillo.",
        claves="Luis Lara Jaramillo;Ministro de Defensa Nacional",
        instrumento="Acuerdo Ministerial N° 321",
        notas="El número 321 consta en el PDF pero el OCR del corpus lo perdió; no se usa como palabra clave."),
    "A2-22": dict(
        respuesta="Se identifican los Acuerdos No. 054 y No. 055, ambos del Ministro de Economía y Finanzas "
                  "(delegaciones de representación).",
        claves="Acuerdo No. 054;Acuerdo No. 055;Economía y Finanzas",
        instrumento="Acuerdos No. 054 y No. 055"),
    "A2-39": dict(
        pregunta="¿El Acuerdo Nro. MDT-2025-065 publicado en el RO 69 fue emitido por el Ministerio del Trabajo "
                 "o por el Ministerio de Turismo?",
        respuesta="Fue emitido por el Ministerio del Trabajo, según el encabezado del Acuerdo Ministerial "
                  "Nro. MDT-2025-065 publicado en el RO 69.",
        claves="MDT-2025-065;Ministerio del Trabajo",
        instrumento="Acuerdo Ministerial Nro. MDT-2025-065"),
    "A2-13": dict(
        respuesta="El Acuerdo Nro. MAATE-MAATE-2025-0027-A lo emite la Sra. Mgs. María Cristina Recalde Larrea, "
                  "Ministra del Ambiente, Agua y Transición Ecológica, encargada.",
        claves="María Cristina Recalde Larrea;MAATE-MAATE-2025-0027-A;Encargada"),
    "A2-18": dict(
        respuesta="Lo emite el Ministerio de Economía y Finanzas (Acuerdo No. 016, subrogación de funciones de "
                  "Ministro al Viceministro de Economía).",
        claves="Economía y Finanzas;016",
        instrumento="Acuerdo No. 016",
        notas=""),
    "A2-24": dict(
        respuesta="Lo emite la Sra. Mgs. Inés María Manzano Díaz, Ministra del Ambiente, Agua y Transición Ecológica.",
        claves="Inés María Manzano Díaz;MAATE-MAATE-2024-0055-A"),
    "A2-25": dict(
        respuesta="Lo suscribe la Sra. Abg. Victoria Adeline Calderón Carrera, Directora de Registro de Movimientos "
                  "Sociales, Cultos, Creencia y Conciencia.",
        claves="Victoria Adeline Calderon Carrera;MDG-SMS-DRMS-2024-0178-A;Directora de Registro de Movimientos Sociales"),
    # A2-40: el abogado indicó que la pregunta era incorrecta (no existe MDI-2026-045; el acuerdo es el No. 0017
    # del Ministerio de Agricultura, Ganadería y Pesca). Pregunta nueva propuesta y aprobada el 2026-12-16; sigue
    # siendo «ambigua»: el RO 282 trae dos acuerdos de ese ministerio con delegaciones (0017 y 18).
    "A2-40": dict(
        pregunta="¿Qué delega el acuerdo del Ministerio de Agricultura, Ganadería y Pesca publicado en el "
                 "Registro Oficial No. 282?",
        respuesta="La pregunta es ambigua: el RO 282 publica dos acuerdos de ese ministerio con delegaciones. "
                  "El No. 0017 delega al titular del Viceministerio de Desarrollo Productivo Agropecuario para "
                  "integrar el Consejo Directivo del FIASA; el No. 18 delega a varios funcionarios como "
                  "representantes en la Ventanilla Única Ecuatoriana (VUE).",
        claves="0017;FIASA;Ventanilla Única Ecuatoriana;Agricultura, Ganadería y Pesca",
        instrumento="Acuerdos Ministeriales No. 0017 y No. 18",
        notas="Ambigua: dos acuerdos del mismo ministerio con delegaciones en la misma edición. Reemplaza la "
              "pregunta original (premisa inexistente MDI-2026-045), adjudicación 2026-12-16."),
}


def main():
    DST.mkdir(exist_ok=True)
    log = []
    done = set()
    for a in ("A1", "A2"):
        wb = openpyxl.load_workbook(SRC / f"consultas_{a}.xlsx")
        ws = wb[f"Consultas_{a}"]
        for row in ws.iter_rows(min_row=2):
            qid = row[0].value
            if qid not in FIX:
                continue
            for field, new in FIX[qid].items():
                cell = row[COL[field] - 1]
                log.append((qid, field, cell.value, new))
                cell.value = new or None
            done.add(qid)
        wb.save(DST / f"consultas_{a}.xlsx")
    with open(DST / "adjudicacion.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["id", "campo", "antes", "después"])
        w.writerows(log)
    missing = set(FIX) - done
    print(f"Aplicadas {len(done)} consultas, {len(log)} campos -> {DST}")
    if missing:
        sys.exit(f"ids no encontrados: {sorted(missing)}")


if __name__ == "__main__":
    main()
