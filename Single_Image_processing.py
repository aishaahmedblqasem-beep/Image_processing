import csv
import cv2
import numpy as np

# ================== الإعدادات (غيّر هنا فقط) ==================
IMAGE_PATH = r"C:\Users\pc\OneDrive\Desktop\image processing\img3.jpg"      # مسار الصورة الضبابية
CLEAR_PATH = None            # مسار الصورة الصافية المقابلة إن وُجدت، مثال: "img3_clear.jpg"
MAX_SIZE = 400               # أكبر بُعد للصورة بالبكسل (يتحكم في الحجم)
PATCH, OMEGA, T0, GAMMA = 15, 0.95, 0.1, 1.0   # معاملات الطريقة (GAMMA < 1 تفتّح الناتج)
GF_RADIUS, GF_EPS = 30, 1e-3                    # معاملات المرشح الموجَّه
np.random.seed(0)            # بذرة ثابتة لإعادة النتائج
# ==============================================================


def load(path):
    im = cv2.imread(path)
    if im is None:
        raise FileNotFoundError("Image not found, check the path: " + str(path))
    return im


def resize_to(im, size):
    s = size / max(im.shape[:2])
    return cv2.resize(im, None, fx=s, fy=s,
                      interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)


# ---------------- الطريقة المقترحة: القناة المعتمة ----------------
def dark_channel(im, patch):
    return cv2.erode(im.min(axis=2), np.ones((patch, patch), np.uint8))


def guided_filter(g, p, r, eps):
    """تنعيم p مع الحفاظ على حواف الدليل g (box filters)."""
    box = lambda x: cv2.boxFilter(x, -1, (2 * r + 1, 2 * r + 1))
    a = (box(g * p) - box(g) * box(p)) / (box(g * g) - box(g) ** 2 + eps)
    return box(a) * g + box(p - a * g)


def dehaze(im, patch=PATCH, omega=OMEGA, t0=T0, gamma=GAMMA, refine=True):
    dark = dark_channel(im, patch)
    n = max(dark.size // 1000, 1)                         # أعلى 0.1% من القناة المعتمة
    cand = im.reshape(-1, 3)[np.argsort(dark.ravel())[-n:]]
    A = np.maximum(cand[cand.sum(axis=1).argmax()], 1e-3)  # ضوء الجو
    t = 1 - omega * dark_channel(im / A, patch)           # خريطة النفاذية
    if refine:
        g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        t = np.clip(guided_filter(g, t, GF_RADIUS, GF_EPS), 0, 1)
    J = (im - A) / np.maximum(t, t0)[..., None] + A       # استعادة الصورة
    return np.clip(J, 0, 1) ** gamma, dark, t


# ---------------- طريقة المقارنة (المطلوبة في الوثيقة) ----------------
def contrast_stretch(im, low=1, high=99):
    out = np.empty_like(im)
    for c in range(3):
        lo, hi = np.percentile(im[..., c], (low, high))
        out[..., c] = np.clip((im[..., c] - lo) / max(hi - lo, 1e-6), 0, 1)
    return out


# ---------------- المقاييس ----------------
def psnr(a, b):
    mse = np.mean((a - b) ** 2)
    return 99.0 if mse == 0 else 10 * np.log10(1 / mse)


def ssim(a, b):
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    g = lambda x: cv2.GaussianBlur(x, (11, 11), 1.5)
    vals = []
    for c in range(3):
        x, y = a[..., c].astype(np.float64), b[..., c].astype(np.float64)
        mx, my = g(x), g(y)
        sxx, syy, sxy = g(x * x) - mx ** 2, g(y * y) - my ** 2, g(x * y) - mx * my
        vals.append((((2 * mx * my + c1) * (2 * sxy + c2)) /
                     ((mx ** 2 + my ** 2 + c1) * (sxx + syy + c2))).mean())
    return float(np.mean(vals))


def no_ref(im):
    """مقاييس بلا مرجع: تباين RMS (أعلى أفضل) ومتوسط القناة المعتمة (أقل = ضباب أقل)."""
    gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    return float(gray.std()), float(dark_channel(im, PATCH).mean())


def metrics(im, clear):
    rms, dk = no_ref(im)
    if clear is None:
        return {"RMS": rms, "dark_mean": dk}
    return {"PSNR": psnr(im, clear), "SSIM": ssim(im, clear), "RMS": rms, "dark_mean": dk}


def show_table(title, rows):
    print("\n" + title)
    keys = list(rows[0][1].keys())
    print(f"{'':28s}" + "".join(f"{k:>11s}" for k in keys))
    for name, m in rows:
        print(f"{name:28s}" + "".join(f"{m[k]:11.3f}" for k in keys))


def label(im, text):
    u = (np.clip(im, 0, 1) * 255).astype(np.uint8).copy()
    cv2.rectangle(u, (0, 0), (u.shape[1], 20), (0, 0, 0), -1)
    cv2.putText(u, text, (4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return u


# ======================= التنفيذ =======================
img = (resize_to(load(IMAGE_PATH), MAX_SIZE)).astype(np.float32) / 255
clear = None
if CLEAR_PATH:
    clear = cv2.resize(load(CLEAR_PATH), (img.shape[1], img.shape[0])).astype(np.float32) / 255

J, dark, t = dehaze(img)
stretch = contrast_stretch(img)

# ---- التجربة 1: مقارنة الطرائق ----
show_table("Experiment 1: method comparison", [
    ("Hazy (no processing)", metrics(img, clear)),
    ("Contrast stretching", metrics(stretch, clear)),
    ("Dark channel (ours)", metrics(J, clear)),
])

# ---- التجربة 2: تغيير حجم الرقعة و omega (مع/بدون المرشح الموجَّه) ----
sweep = []
for refine in (False, True):
    for patch in (3, 7, 15, 31, 51):
        for omega in (0.7, 0.85, 0.95):
            Jx = dehaze(img, patch=patch, omega=omega, refine=refine)[0]
            m = metrics(Jx, clear)
            sweep.append({"refine": refine, "patch": patch, "omega": omega, **m})
keys = list(sweep[0].keys())
with open("sweep.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=keys)
    w.writeheader()
    w.writerows(sweep)
show_table("Experiment 2: parameter sweep (omega = 0.95)", [
    (f"patch={r['patch']:2d}  guided={'yes' if r['refine'] else 'no '}",
     {k: r[k] for k in keys if k not in ("refine", "patch", "omega")})
    for r in sweep if r["omega"] == 0.95])
print("\nAll sweep results saved to sweep.csv")

# ---- الصور: الصف الأول مراحل الطريقة، والثاني المقارنة ----
to3 = lambda x: cv2.cvtColor(x.astype(np.float32), cv2.COLOR_GRAY2BGR)
row1 = np.hstack([label(img, "Original"), label(to3(dark), "Dark channel"), label(to3(t), "Transmission")])
last = label(clear, "Ground truth") if clear is not None else label(img, "Original")
row2 = np.hstack([label(J, "Dehazed (ours)"), label(stretch, "Contrast stretching"), last])
out = np.vstack([row1, row2])
cv2.imwrite("result.png", out)
cv2.imshow("Result", out)
cv2.waitKey(0)
