"""Zip runs/<name> into runs/<name>.zip. Usage: python zip_run.py <name>"""
import os, shutil, sys
R = r"D:\inter iit\high-speed-locomotion-for-wheeled-quadrupeds\runs"
n = sys.argv[1]
p = shutil.make_archive(os.path.join(R, n), "zip", R, n)
print(p, os.path.getsize(p))
