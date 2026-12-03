import cv2
import numpy as np

def estimate_noise(img):
    lap = cv2.Laplacian(img, cv2.CV_32F)
    return float(lap.var())

def denoise_image_adaptive(img):
    noise_level = estimate_noise(img)
    if noise_level > 4500:
        h = 60
        idx_th = 0.08
        mode_name = 'max_high_noise'
    elif noise_level > 4000:
        h = 80
        idx_th = 0.07
        mode_name = 'super_high_noise'
    elif noise_level > 3000:
        h = 60
        idx_th = 0.07
        mode_name = 'high_noise'
    elif noise_level > 2000:
        h = 40
        idx_th = 0.13
        mode_name = 'high_noise'
    elif noise_level > 900:
        h = 35
        idx_th = 0.06
        mode_name = 'medium_noise'
    else:
        h = 25
        idx_th = 0.06
        mode_name = 'normal'
    den = cv2.fastNlMeansDenoising(img, None, h=h, templateWindowSize=7, searchWindowSize=21)
    den = cv2.GaussianBlur(den, (3, 3), 0)
    return (den, idx_th, noise_level, mode_name)

def smooth_curve(curve, k=21):
    if k < 3:
        return curve.astype(np.float32)
    if k % 2 == 0:
        k += 1
    pad = k // 2
    curve = curve.astype(np.float32)
    curve_pad = np.pad(curve, (pad, pad), mode='edge')
    kernel = np.ones(k, dtype=np.float32) / k
    return np.convolve(curve_pad, kernel, mode='valid').astype(np.float32)

def detect_top_boundary(img, idx_th=0.15):
    blur = cv2.GaussianBlur(img, (5, 5), 0)
    grad_y = cv2.Sobel(blur, cv2.CV_32F, 0, 1, ksize=3)
    grad_y = np.abs(grad_y)
    grad_y = grad_y / (grad_y.max() + 1e-06)
    (h, w) = grad_y.shape
    curve = np.zeros(w, dtype=np.float32)
    for x in range(w):
        col = grad_y[:, x]
        idx = np.where(col > idx_th)[0]
        if len(idx) > 0:
            curve[x] = idx[0]
        else:
            curve[x] = 0
    return curve

def detrend_curve(curve):
    x = np.arange(len(curve), dtype=np.float32)
    p = np.polyfit(x, curve, deg=1)
    trend = np.polyval(p, x)
    flat = curve - trend
    return (flat.astype(np.float32), trend.astype(np.float32))

def repair_central_peak(curve, center_ratio=(0.43, 0.57), detect_ratio=(0.45, 0.55)):
    y = curve.astype(np.float32).copy()
    w = len(y)
    left = int(w * center_ratio[0])
    right = int(w * center_ratio[1])
    dleft = int(w * detect_ratio[0])
    dright = int(w * detect_ratio[1])
    if right <= left or dright <= dleft + 4:
        return (y, False)
    x0 = int(np.argmin(y[dleft:dright]) + dleft)
    l1 = max(left, x0 - 18)
    l2 = max(left + 1, x0 - 8)
    r1 = min(right - 1, x0 + 8)
    r2 = min(right, x0 + 18)
    if l2 <= l1 or r2 <= r1:
        return (y, False)
    left_block = y[l1:l2]
    right_block = y[r1:r2]
    if len(left_block) == 0 or len(right_block) == 0:
        return (y, False)
    left_sh = float(np.median(left_block))
    right_sh = float(np.median(right_block))
    shoulder_mean = 0.5 * (left_sh + right_sh)
    peak_prom = shoulder_mean - float(y[x0])
    if peak_prom < 8.0:
        return (y, False)
    base = smooth_curve(y, k=81)
    diff = base - y
    thr = max(4.0, 0.35 * max(peak_prom, float(diff[x0])))
    l = x0
    while l > left and diff[l] > thr:
        l -= 1
    r = x0
    while r < right - 1 and diff[r] > thr:
        r += 1
    width = r - l + 1
    if width < 5 or width > 45:
        return (y, False)
    ls0 = max(left, l - 4)
    ls1 = max(left + 1, l - 1)
    rs0 = min(right - 1, r + 1)
    rs1 = min(right, r + 5)
    if ls1 <= ls0 or rs1 <= rs0:
        return (y, False)
    yl = float(np.median(y[ls0:ls1]))
    yr = float(np.median(y[rs0:rs1]))
    target = np.linspace(yl, yr, width).astype(np.float32)
    target += 1.0
    repaired = y.copy()
    for (i, xx) in enumerate(range(l, r + 1)):
        if repaired[xx] < target[i]:
            t = i / max(width - 1, 1)
            alpha = 0.55 + 0.4 * np.sin(np.pi * t)
            repaired[xx] = (1.0 - alpha) * repaired[xx] + alpha * target[i]
    repaired = smooth_curve(repaired, k=7)
    return (repaired.astype(np.float32), True)

def repair_central_sink(curve, center_ratio=(0.43, 0.57)):
    y = curve.astype(np.float32).copy()
    w = len(y)
    left = int(w * center_ratio[0])
    right = int(w * center_ratio[1])
    if right <= left:
        return (y, False)
    base = smooth_curve(y, k=81)
    diff = y - base
    diff_mid = diff[left:right]
    if len(diff_mid) == 0:
        return (y, False)
    max_diff = float(np.max(diff_mid))
    if max_diff < 12:
        return (y, False)
    x0 = int(np.argmax(diff_mid) + left)
    thr = max(6.0, max_diff * 0.5)
    l = x0
    while l > left and diff[l] > thr:
        l -= 1
    r = x0
    while r < right - 1 and diff[r] > thr:
        r += 1
    width = r - l + 1
    if width > 90:
        return (y, False)
    target = base.copy()
    target = target + 4.0
    repaired = y.copy()
    xs = np.arange(l, r + 1)
    if len(xs) > 1:
        alpha = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, len(xs)))
    else:
        alpha = np.array([1.0], dtype=np.float32)
    for (i, xx) in enumerate(xs):
        if repaired[xx] > target[xx]:
            blend = 0.35 + 0.65 * np.sin(np.pi * i / max(len(xs) - 1, 1))
            repaired[xx] = (1.0 - blend) * repaired[xx] + blend * target[xx]
    repaired = smooth_curve(repaired, k=11)
    return (repaired.astype(np.float32), True)

def find_fovea(curve, use_detrend=True, center_ratio=(0.43, 0.57)):
    w = len(curve)
    left = int(w * center_ratio[0])
    right = int(w * center_ratio[1])
    if right <= left:
        left = int(w * 0.43)
        right = int(w * 0.57)
    if use_detrend:
        (flat, _) = detrend_curve(curve)
        x = int(np.argmax(flat[left:right]) + left)
    else:
        x = int(np.argmax(curve[left:right]) + left)
    y = int(curve[x])
    return (x, y, left, right)

def draw_result(img, raw_curve, final_curve, fovea, left=None, right=None, noise_level=None, mode_name=None, repaired_peak=False, repaired_sink=False):
    vis = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    (h, w) = vis.shape[:2]
    for x in range(len(raw_curve)):
        y = int(np.clip(raw_curve[x], 0, h - 1))
        cv2.circle(vis, (x, y), 1, (255, 255, 0), -1)
    for x in range(len(final_curve)):
        y = int(np.clip(final_curve[x], 0, h - 1))
        cv2.circle(vis, (x, y), 1, (0, 255, 0), -1)
    if left is not None and right is not None:
        left = int(np.clip(left, 0, w - 1))
        right = int(np.clip(right, 0, w - 1))
        cv2.line(vis, (left, 0), (left, h - 1), (0, 255, 255), 1)
        cv2.line(vis, (right, 0), (right, h - 1), (0, 255, 255), 1)
    (x, y) = fovea
    x = int(np.clip(x, 0, w - 1))
    y = int(np.clip(y, 0, h - 1))
    cv2.circle(vis, (x, y), 6, (0, 0, 255), -1)
    text1 = f'pit=({x},{y})'
    cv2.putText(vis, text1, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 255), 2, cv2.LINE_AA)
    if noise_level is not None and mode_name is not None:
        text2 = f'noise={noise_level:.1f}, mode={mode_name}'
        cv2.putText(vis, text2, (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2, cv2.LINE_AA)
    text3 = f"repair_peak={('yes' if repaired_peak else 'no')}"
    cv2.putText(vis, text3, (10, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 2, cv2.LINE_AA)
    text4 = f"repair_sink={('yes' if repaired_sink else 'no')}"
    cv2.putText(vis, text4, (10, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 2, cv2.LINE_AA)
    return vis

def locate(image, center_ratio=(0.43, 0.57)):
    if min(image.shape[:2]) < 32:
        raise ValueError('Fovea localization requires an image of at least 32 x 32 pixels')
    if not 0 <= center_ratio[0] < center_ratio[1] <= 1:
        raise ValueError('Search range must satisfy 0 <= left < right <= 1')
    denoised, threshold, noise, mode = denoise_image_adaptive(image)
    raw = smooth_curve(detect_top_boundary(denoised, threshold), 21)
    curve, peak = repair_central_peak(raw, center_ratio=center_ratio)
    curve, sink = repair_central_sink(curve, center_ratio=center_ratio)
    x, y, left, right = find_fovea(curve, center_ratio=center_ratio)
    preview = draw_result(image, raw, curve, (x, y), left, right, noise, mode, peak, sink)
    return x, y, preview
