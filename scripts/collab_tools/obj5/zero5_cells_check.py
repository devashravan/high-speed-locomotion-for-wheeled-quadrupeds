"""Print zero5's default battery cells and the extra (named-only) cells."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import zero5
print("default:", zero5.DEFAULT_CELLS)
print("extra  :", sorted(set(zero5.CELLS) - set(zero5.DEFAULT_CELLS)))
