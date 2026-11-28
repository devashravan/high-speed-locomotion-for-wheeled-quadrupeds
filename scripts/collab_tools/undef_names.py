"""Rough undefined-name check (module-level static scan) for a Python file. Usage: undef_names.py <file> [...]"""
import ast
import builtins
import sys

for f in sys.argv[1:]:
    t = ast.parse(open(f, encoding="utf-8").read())
    defined = {n.id for n in ast.walk(t) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
    defined |= {a.asname or a.name.split(".")[0] for n in ast.walk(t) if isinstance(n, (ast.Import, ast.ImportFrom))
                for a in n.names}
    defined |= {n.name for n in ast.walk(t) if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
    defined |= {a.arg for n in ast.walk(t) if isinstance(n, ast.arguments)
                for a in n.args + n.kwonlyargs + n.posonlyargs + ([n.vararg] if n.vararg else []) + ([n.kwarg] if n.kwarg else [])}
    defined |= {n.name for n in ast.walk(t) if isinstance(n, ast.ExceptHandler) and n.name}
    used = {n.id for n in ast.walk(t) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
    print(f, "undefined:", sorted(used - defined - set(dir(builtins))))
