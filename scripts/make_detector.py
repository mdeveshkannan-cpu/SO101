"""Bake a new word list into the detector (only needed to change the words).

Use a separate environment, because ultralytics replaces the OpenCV this project uses:

    py -m venv D:\\SO101_pUSH\\yolo-venv
    D:\\SO101_pUSH\\yolo-venv\\Scripts\\pip install ultralytics onnx onnxslim onnxruntime git+https://github.com/ultralytics/CLIP.git
    D:\\SO101_pUSH\\yolo-venv\\Scripts\\python scripts\\make_detector.py --words "mug,ball,pliers,my green box"

Downloads about 330 MB the first time. YOLOE weights are AGPL-3.0 (Ultralytics).
"""
import argparse
import shutil
from pathlib import Path

WORDS = ("pen,pencil,marker pen,highlighter,eraser,pencil sharpener,ruler,scissors,stapler,glue stick,tape roll,"
         "tape dispenser,paper clip,binder clip,sticky notes,notebook,correction tape,utility knife,calculator,pencil case,usb stick,computer mouse,phone,"
         "charger,cable,earphones,headphones,game controller,remote control,battery,mug,cup,bottle,ball,pliers,"
         "screwdriver,screw,keys,coin,glasses,watch,rubber duck,toy,cube,box,tool,object")

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--words", default=WORDS)
ap.add_argument("--size", default="s", choices=list("sml"), help="s = fast and best on the real gripper pictures")
a = ap.parse_args()

from ultralytics import YOLOE  # noqa: E402

m = YOLOE(f"yoloe-26{a.size}-seg.pt")
m.set_classes([w.strip() for w in a.words.split(",") if w.strip()])
f = m.export(format="onnx", imgsz=640, simplify=True, opset=17)
out = Path(__file__).resolve().parent.parent / "model" / "detector.onnx"
shutil.copy(f, out)
print("saved", out)
