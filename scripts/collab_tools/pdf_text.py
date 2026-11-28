"""Extract the text of a PDF to a .txt file (page markers kept). Usage: pdf_text.py <pdf> <out.txt>"""
import sys

try:
    from pypdf import PdfReader
except ImportError:
    from PyPDF2 import PdfReader

r = PdfReader(sys.argv[1])
with open(sys.argv[2], "w", encoding="utf-8") as f:
    for i, p in enumerate(r.pages):
        f.write(f"\n===== page {i + 1} / {len(r.pages)} =====\n")
        f.write(p.extract_text() or "")
print("pages", len(r.pages))
