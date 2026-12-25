"""python -m MCP_Server.listen song.wav [other.wav] [--bpm 128] [--picture out.png]"""
import argparse
import sys

from . import compare, hear, sheet

p = argparse.ArgumentParser(description="Describe an audio file in words, or compare two.")
p.add_argument("files", nargs="+", metavar="file")
p.add_argument("--bpm", type=float)
p.add_argument("--first-downbeat", type=float, metavar="SECONDS")
p.add_argument("--picture", metavar="PNG")
a = p.parse_args()
sys.stdout.reconfigure(encoding="utf-8")
if len(a.files) > 2:
    p.error("give one file, or two to compare")
if len(a.files) == 2:
    print(compare(*a.files))
else:
    heard = hear(a.files[0], a.bpm, a.first_downbeat)
    print(sheet(heard))
    if a.picture:
        from .picture import picture
        with open(a.picture, "wb") as f:
            f.write(picture(heard))
