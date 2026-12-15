"""Copia literal de los prompts del sistema y de los experimentos a prompts/ (texto plano).

Busca, con el AST, las asignaciones a nombres que contienen 'prompt' en los archivos listados y guarda el
código fuente exacto de cada una (cadena o f-string). Uso, desde la raíz del repositorio:
    python scripts/release/extract_prompts.py
"""
import ast
from pathlib import Path

FILES = ["ai/rag.py", "scripts/revision/gen_synthetic.py", "scripts/revision/gen_paraphrase.py"]
out = Path("prompts")
out.mkdir(exist_ok=True)
index = []
for f in FILES:
    src = Path(f).read_text(encoding="utf-8")
    tree = ast.parse(src)
    func = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            for child in ast.walk(node):
                func.setdefault(id(child), node.name)
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if "prompt" in name.lower() and isinstance(node.value, (ast.Constant, ast.JoinedStr, ast.Call)):
                seg = ast.get_source_segment(src, node.value)
                where = func.get(id(node), "module")
                fn = out / f"{Path(f).stem}__{where}__{name}__L{node.lineno}.txt"
                fn.write_text(f"# {f}, line {node.lineno}, {where}\n{seg}\n", encoding="utf-8")
                index.append(f"- `{fn.name}`: `{f}` line {node.lineno} ({where})")
(out / "INDEX.md").write_text("# Prompts (copia literal del código)\n\n" + "\n".join(index) + "\n", encoding="utf-8")
print("\n".join(index))
