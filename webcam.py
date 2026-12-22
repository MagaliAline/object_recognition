"""Detection d'objets en temps reel avec la webcam.

Usage :
    python webcam.py                 
    python webcam.py --camera 1   
    python webcam.py --conf 0.5     

Appuyer sur "q" pour quitter, "s" pour enregistrer une capture.
"""
import argparse
import time
from pathlib import Path

import cv2
from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser(description="Detection d'objets via webcam")
    parser.add_argument("--camera", type=int, default=0, help="Index de la webcam")
    parser.add_argument("--model", default="yolo11n.pt", help="Modele YOLO a utiliser")
    parser.add_argument("--conf", type=float, default=0.4, help="Confiance minimale (0-1)")
    args = parser.parse_args()

    model = YOLO(args.model)  # telecharge automatiquement la 1re fois
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise SystemExit(f"Impossible d'ouvrir la webcam {args.camera}")

    out_dir = Path("output")
    prev = time.time()
    print("Webcam lancee. 'q' pour quitter, 's' pour une capture.")

    while True:
        ok, frame = cap.read()
        if not ok:
            print("Plus d'image recue de la webcam.")
            break

        results = model(frame, conf=args.conf, verbose=False)
        annotated = results[0].plot()

        # Affichage des images par seconde
        now = time.time()
        fps = 1 / max(now - prev, 1e-6)
        prev = now
        cv2.putText(annotated, f"{fps:.1f} FPS", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        cv2.imshow("Reconnaissance d'objets - q pour quitter", annotated)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("s"):
            out_dir.mkdir(exist_ok=True)
            path = out_dir / f"capture_{int(now)}.jpg"
            cv2.imwrite(str(path), annotated)
            print(f"Capture enregistree : {path}")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
