#!/usr/bin/env python3
"""Regenerate the tables and numbers of the paper from the frozen results and compare them
byte for byte with the typeset copies in paper_c1_en/generated/. Exit 0 = identical."""
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "study"))
import make_tex_c1  # noqa: E402

with tempfile.TemporaryDirectory() as tmp:
    make_tex_c1.build_en(Path(tmp))
    bad = [n for n in make_tex_c1.GENERATED_FILES
           if (Path(tmp) / n).read_bytes() != (ROOT / "paper_c1_en" / "generated" / n).read_bytes()]
for n in make_tex_c1.GENERATED_FILES:
    print(("DIFFERS  " if n in bad else "same     ") + n)
sys.exit(1 if bad else 0)
