"""Parse each given Python file (syntax check only). Usage: python check_syntax.py file [...]"""
import ast, sys
for f in sys.argv[1:]:
    ast.parse(open(f, encoding="utf-8").read())
    print("syntax ok", f)
