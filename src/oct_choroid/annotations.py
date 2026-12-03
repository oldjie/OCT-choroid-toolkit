from pathlib import Path
import json
import numpy as np

BOUNDARIES = ('BM', 'MID', 'CSI')
LABELS = {'1': 0, '2': 1, '3': 2, 'BM': 0, 'MID': 1, 'CSI': 2}

def dense_curve(points, width):
    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 2 or len(points) < 2 or not np.isfinite(points).all():
        raise ValueError('Each boundary needs at least two finite [x, y] points')
    # Preserve the legacy convention: the last value wins for duplicate x.
    unique = dict(points.tolist())
    if len(unique) < 2:
        raise ValueError('Each boundary needs at least two distinct x coordinates')
    xs = np.array(sorted(unique))
    ys = np.array([unique[x] for x in xs])
    return np.interp(np.arange(width), xs, ys)

def read_annotations(path, fallback_size=(512, 496)):
    payload = json.loads(Path(path).read_text(encoding='utf-8-sig'))
    width = int(payload.get('imageWidth') or fallback_size[0])
    height = int(payload.get('imageHeight') or fallback_size[1])
    if width < 2 or height < 2:
        raise ValueError('Annotation dimensions must be at least 2 x 2')
    curves = [None] * 3
    for shape in payload.get('shapes', []):
        label = str(shape.get('label', '')).strip().upper()
        if label not in LABELS:
            continue
        index = LABELS[label]
        if curves[index] is not None:
            raise ValueError(f'Duplicate boundary: {BOUNDARIES[index]}')
        points = np.asarray(shape['points'], dtype=float)
        curve = dense_curve(points, width)
        if np.any(curve < 0) or np.any(curve > height - 1):
            raise ValueError('Boundary is outside the annotation image height')
        if np.any(points[:, 0] < 0) or np.any(points[:, 0] > width - 1):
            raise ValueError('Boundary is outside the annotation image width')
        curves[index] = curve
    if any(c is None for c in curves):
        raise ValueError('Required labels: 1/BM, 2/MID and 3/CSI')
    if np.any(curves[0] > curves[1]) or np.any(curves[1] > curves[2]):
        raise ValueError('Boundaries cross: expected BM <= MID <= CSI')
    # imageData is deliberately never decoded or exported.
    return np.stack(curves), width, height
