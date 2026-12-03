from pathlib import Path
import csv
import cv2
import numpy as np

IMAGE_SUFFIXES = {'.png', '.jpg', '.jpeg', '.tif', '.tiff', '.bmp'}

def image_files(path):
    path = Path(path)
    files = [path] if path.is_file() else sorted(p for p in path.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
    if not files or any(p.suffix.lower() not in IMAGE_SUFFIXES for p in files):
        raise ValueError('No supported images found')
    stems = [p.stem for p in files]
    if len(set(stems)) != len(stems):
        raise ValueError('Image stems must be unique, including across extensions')
    return files

def read_image(path, grayscale=True):
    flags = cv2.IMREAD_GRAYSCALE if grayscale else cv2.IMREAD_COLOR
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), flags)
    if image is None:
        raise ValueError(f'Cannot decode image: {path}')
    return image

def write_image(path, image):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(path.suffix, image)
    if not ok:
        raise ValueError(f'Cannot encode image: {path}')
    encoded.tofile(path)

def write_csv(path, rows):
    if not rows:
        raise ValueError('No rows to export')
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def overlay(image, curves):
    result = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR) if image.ndim == 2 else image.copy()
    height, width = result.shape[:2]
    for curve, color in zip(curves, [(0, 255, 255), (255, 0, 0), (0, 0, 255)]):
        points = np.column_stack((np.arange(width), np.clip(np.rint(curve), 0, height - 1))).astype(np.int32)
        cv2.polylines(result, [points], False, color, 2)
    return result
