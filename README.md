# Reconnaissance d'objets

Détection d'objets avec **YOLO11** (Ultralytics) et **OpenCV**, sur CPU (aucune carte graphique requise).
Le modèle pré-entraîné reconnaît 80 catégories d'objets courants (personne, voiture, chien, tasse, téléphone, chaise...).

## Installation

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

Le modèle `yolo11n.pt` (~5 Mo) est téléchargé automatiquement au premier lancement.

## Utilisation

### Webcam en temps réel
```powershell
python webcam.py
```
- `q` : quitter
- `s` : enregistrer une capture dans `output/`

Options : `--camera 1` (autre webcam), `--conf 0.5` (seuil de confiance), `--model yolo11s.pt` (modèle plus précis mais plus lent).

### Image, vidéo ou dossier
```powershell
python detect.py examples/bus.jpg
python detect.py ma_video.mp4
python detect.py mon_dossier/ --show
```
Les résultats annotés sont enregistrés dans `output/detect/`.

## Modèles disponibles

| Modèle | Taille | Vitesse CPU | Précision |
|---|---|---|---|
| `yolo11n.pt` | 5 Mo | rapide | correcte |
| `yolo11s.pt` | 19 Mo | moyenne | bonne |
| `yolo11m.pt` | 39 Mo | lente | très bonne |

## Aller plus loin : reconnaître ses propres objets

1. Prendre 100 à 300 photos par objet.
2. Annoter (dessiner les cadres) avec [Roboflow](https://roboflow.com) ou [Label Studio](https://labelstud.io), exporter au format YOLO.
3. Entraîner (de préférence sur Google Colab, GPU gratuit) :
   ```python
   from ultralytics import YOLO
   YOLO("yolo11n.pt").train(data="mon_dataset.yaml", epochs=50, imgsz=640)
   ```
4. Utiliser le modèle obtenu : `python webcam.py --model runs/detect/train/weights/best.pt`
