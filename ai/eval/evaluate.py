import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from rag import ask, search

GOLDEN_PATH = Path(__file__).parent / "golden_set.json"

ABSTENTION_PHRASES = [
    "no se encontró información",
    "no se encuentra información",
    "no hay información",
    "evidencia suficiente",
    "no puedo responder",
    "no tengo información",
]


def page_overlap(chunk_pages, expected_pages):
    c_start, c_end = chunk_pages
    e_start, e_end = expected_pages
    return not (c_end < e_start or c_start > e_end)


def retrieval_hit(result, item):
    if item["doc"] is None:
        return True
    for r in result:
        if r["document"] == item["doc"]:
            pages = (r.get("page_start", r["page"]), r.get("page_end", r["page"]))
            if page_overlap(pages, item["pages"]):
                return True
    return False


def is_abstention(answer):
    return any(p in answer.lower() for p in ABSTENTION_PHRASES)


def keywords_in(answer, keywords):
    lower = answer.lower()
    return [k for k in keywords if k.lower() not in lower]


def evaluate(top_k=5, run_answers=True):
    golden = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))

    answer_items = [g for g in golden if g["expect"] == "answer"]
    abstain_items = [g for g in golden if g["expect"] == "abstain"]

    retrieval_ok = 0
    for item in answer_items:
        res = search(item["question"], top_k=top_k)
        if retrieval_hit(res, item):
            retrieval_ok += 1

    print(f"=== MÉTRICAS DE RECUPERACIÓN (top {top_k}) ===")
    print(f"Recall@{top_k} (documento correcto): {retrieval_ok}/{len(answer_items)} = {retrieval_ok/len(answer_items):.1%}")

    if not run_answers:
        return

    print("\n=== MÉTRICAS DE RESPUESTA ===")
    answer_ok = 0
    abstain_ok = 0
    for item in answer_items:
        result = ask(item["question"], top_k=top_k)
        if result["hasEvidence"] and not result["answer"].startswith("No se encontró"):
            missing = keywords_in(result["answer"], item["keywords"])
            ok = len(missing) == 0
            answer_ok += ok
            status = "OK " if ok else "FALLA"
            print(f"[{status}] #{item['id']} {item['question'][:60]}")
            if not ok:
                print(f"        faltan términos: {missing} | respuesta: {result['answer'][:150]}")
        else:
            print(f"[FALLA] #{item['id']} {item['question'][:60]} (se abstuvo sin ser esperado)")

    for item in abstain_items:
        result = ask(item["question"], top_k=top_k)
        abstained = not result["hasEvidence"] or is_abstention(result["answer"])
        abstain_ok += abstained
        status = "OK " if abstained else "FALLA"
        print(f"[{status}] #{item['id']} {item['question'][:60]}")
        if not abstained:
            print(f"        respondió: {result['answer'][:150]}")

    total = len(answer_items) + len(abstain_items)
    correct = answer_ok + abstain_ok
    print(f"\nPrecisión de respuestas: {correct}/{total} = {correct/total:.1%}")
    print(f"  - Preguntas con respuesta correcta: {answer_ok}/{len(answer_items)}")
    print(f"  - Abstenciones correctas: {abstain_ok}/{len(abstain_items)}")


if __name__ == "__main__":
    top_k = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    run_answers = len(sys.argv) < 3 or sys.argv[2] != "--retrieval-only"
    evaluate(top_k=top_k, run_answers=run_answers)
