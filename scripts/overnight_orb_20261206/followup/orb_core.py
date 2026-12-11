"""獨立版 ORB 抽取／比對（與 exp.py 的 extract／knn／geom 邏輯相同，只依賴 cv2、numpy），給 Jetson 與大圖測試用。"""
import cv2, numpy as np
SKIP = 14
def extract(gray, nf, side):
    h, w = gray.shape
    if max(h, w) > side:
        sc = side / max(h, w)
        gray = cv2.resize(gray, (max(32, round(w*sc)), max(32, round(h*sc))), interpolation=cv2.INTER_AREA)
        h, w = gray.shape
    if min(h, w) < 32: return None
    det = cv2.ORB_create(nfeatures=nf, scaleFactor=1.2, nlevels=8, edgeThreshold=15, patchSize=31, fastThreshold=10)
    kps, des = det.detectAndCompute(gray, None)
    if des is None or len(kps) < 8: return None
    pts = np.asarray([k.pt for k in kps], np.float32)
    _, u = np.unique(np.rint(pts / 2).astype(np.int32), axis=0, return_index=True)
    u = np.sort(u)[:nf]
    if len(u) < 8: return None
    return np.ascontiguousarray(pts[u]), np.ascontiguousarray(des[u]), (w, h)
def knn(a, b, bf):
    if a is None or b is None: return None
    out = []
    for pr in bf.knnMatch(a[1], b[1], k=2):
        if len(pr) == 2 and pr[0].distance <= 64 and pr[0].distance < 0.80 * pr[1].distance:
            out.append((pr[0].queryIdx, pr[0].trainIdx, pr[0].distance, pr[1].distance))
    return out
def geom(a, b, m, ratio, reproj, skip=SKIP):
    best = {}
    for q, t, d, d2 in m:
        if d >= ratio * d2: continue
        if t not in best or d < best[t][1]: best[t] = (q, d)
    if len(best) < skip: return 0
    ia = [v[0] for v in best.values()]; ib = list(best)
    H, mk = cv2.findHomography(a[0][ia].reshape(-1, 1, 2), b[0][ib].reshape(-1, 1, 2), cv2.RANSAC, reproj, maxIters=1000, confidence=0.995)
    if H is None: return 0
    mk = mk.ravel().astype(bool); n = int(mk.sum())
    if n < 8 or abs(float(np.linalg.det(H[:2, :2]))) < 1e-4: return 0
    A = a[0][ia][mk]; B = b[0][ib][mk]
    if cv2.contourArea(cv2.convexHull(A)) / (a[2][0]*a[2][1]) < 0.015: return 0
    if cv2.contourArea(cv2.convexHull(B)) / (b[2][0]*b[2][1]) < 0.015: return 0
    return n
def score(fa, fb, cfg, bf, skip=SKIP):
    m = knn(fa, fb, bf)
    if m is None or len(m) < 8: return 0
    return geom(fa, fb, m, cfg[2], cfg[3], skip)
