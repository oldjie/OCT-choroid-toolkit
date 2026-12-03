import numpy as np

def measurement_columns(fovea_x, width, columns=None, offsets_um=None, scan_width_um=None):
    if not np.isfinite(fovea_x) or not 0 <= fovea_x <= width - 1:
        raise ValueError('Fovea x must lie inside the image')
    if columns is not None:
        positions = columns
    elif offsets_um is not None:
        if scan_width_um is None or not np.isfinite(scan_width_um) or scan_width_um <= 0:
            raise ValueError('--offsets-um requires a positive --scan-width-um')
        positions = [fovea_x + offset * width / scan_width_um for offset in offsets_um]
    else:
        positions = [0, fovea_x - width / 4, fovea_x, fovea_x + width / 4, width - 1]
    if not len(positions) or not np.isfinite(positions).all():
        raise ValueError('Measurement positions must be finite and nonempty')
    # Legacy five-point mode clips near the image margins; explicit positions do not.
    if columns is not None or offsets_um is not None:
        if any(x < 0 or x > width - 1 for x in positions):
            raise ValueError('Requested measurement position is outside the image')
    return [int(np.clip(round(x), 0, width - 1)) for x in positions]

def measure(curves, fovea_x, height=496, scan_height_um=2000.0, columns=None, offsets_um=None, scan_width_um=None):
    if not np.isfinite(scan_height_um) or scan_height_um <= 0:
        raise ValueError('Scan height must be positive and finite')
    width = curves.shape[1]
    xs = measurement_columns(fovea_x, width, columns, offsets_um, scan_width_um)
    names = ['D', 'B', 'A', 'C', 'E'] if columns is None and offsets_um is None else [f'P{i + 1}' for i in range(len(xs))]
    scale = scan_height_um / height
    rows = []
    for name, x in zip(names, xs):
        bm, mid, csi = curves[:, x]
        total, large = float(csi - bm), float(csi - mid)
        rows.append(dict(point=name, x_px=x, choroid_px=total, large_vessel_px=large,
                         choroid_um=total * scale, large_vessel_um=large * scale))
    return rows
