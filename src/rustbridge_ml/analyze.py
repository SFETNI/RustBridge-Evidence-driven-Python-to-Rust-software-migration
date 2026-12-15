import ast
from pathlib import Path


DYNAMIC = {"eval", "exec", "__import__", "getattr", "setattr", "globals", "locals"}
SUPPORTED_LIBRARIES = {"numpy", "math", "statistics"}


def analyze(path: Path) -> dict:
    files = [path] if path.is_file() else sorted(p for p in path.rglob("*.py") if not any(part.startswith(".") or part in {"venv", "target", "build", "dist", "__pycache__"} for part in p.relative_to(path).parts))
    if not files:
        raise ValueError("No Python files found")
    entries = []
    for file in files:
        if file.suffix != ".py":
            raise ValueError("Expected a Python source file")
        try:
            tree = ast.parse(file.read_text(encoding="utf-8"), filename=str(file))
        except (SyntaxError, UnicodeError) as exc:
            entries.append({"file": str(file), "status": "parse_error", "error": str(exc)})
            continue
        imports = set()
        for n in ast.walk(tree):
            if isinstance(n, ast.Import):
                imports.update(a.name.split(".")[0] for a in n.names)
            elif isinstance(n, ast.ImportFrom):
                imports.add((n.module or "<relative>").split(".")[0])
        funcs = []
        for n in tree.body:
            if not isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            args = n.args.posonlyargs + n.args.args + n.args.kwonlyargs
            if n.args.vararg:
                args.append(n.args.vararg)
            if n.args.kwarg:
                args.append(n.args.kwarg)
            flags = []
            if n.returns is None or any(a.annotation is None for a in args):
                flags.append("incomplete_annotations")
            if isinstance(n, ast.AsyncFunctionDef):
                flags.append("async")
            if n.decorator_list:
                flags.append("decorators")
            if any(isinstance(c, ast.Call) and isinstance(c.func, ast.Name) and c.func.id in DYNAMIC for c in ast.walk(n)):
                flags.append("dynamic_calls")
            if imports - SUPPORTED_LIBRARIES:
                flags.append("unreviewed_module_imports")
            funcs.append({"name": n.name, "line": n.lineno, "arguments": [{"name": a.arg, "annotation": ast.unparse(a.annotation) if a.annotation else None} for a in args], "returns": ast.unparse(n.returns) if n.returns else None, "risk_flags": flags, "recommendation": "manual_review" if flags else "candidate_for_contract_review"})
        entries.append({"file": str(file), "status": "parsed", "imports": sorted(imports), "functions": funcs})
    return {"scope": "AST inventory only; no execution, dependency resolution, semantic inference, or proof of migratability", "files": entries}
