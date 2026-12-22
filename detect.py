"""Detection d'objets sur une image, une video ou un dossier d'images.

Usage :
    python detect.py photo.jpg
    python detect.py video.mp4
    python detect.py dossier_images/
    python detect.py photo.jpg --show 

Les resultats annotes sont enregistres dans le dossier output/.
"""
import argparse
from collections import Counter
from pathlib import Path

from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser(description="Detection d'objets sur fichiers")
    parser.add_argument("source", help="Image, video ou dossier")
    parser.add_argument("--model", default="yolo11n.pt", help="Modele YOLO a utiliser")
    parser.add_argument("--conf", type=float, default=0.4, help="Confiance minimale (0-1)")
    parser.add_argument("--show", action="store_true", help="Afficher le resultat")
    args = parser.parse_args()

    model = YOLO(args.model)
    results = model.predict(
        source=args.source,
        conf=args.conf,
        save=True,
        project=str(Path("output").resolve()),
        name="detect",
        exist_ok=True,
        show=args.show,
        stream=True,      
        verbose=False,
    )

    total = Counter()
    for r in results:
        names = [model.names[int(c)] for c in r.boxes.cls]
        total.update(names)
        if names:
            print(f"{r.path}: {', '.join(f'{n} x{k}' for n, k in Counter(names).items())}")

    print("\nTotal des objets detectes :")
    for name, count in total.most_common():
        print(f"  {name}: {count}")
    print("\nResultats enregistres dans output/detect/")


if __name__ == "__main__":
    main()
