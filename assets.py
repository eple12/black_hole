"""Background panorama: downloads ESO's Milky Way 360° panorama once and
caches it locally. If the download fails (offline, URL gone) a procedural
starfield is generated instead so the simulation always runs.

ESO/S. Brunier panorama is CC BY 4.0 — credit: ESO/S. Brunier.
"""
import ssl
import sys
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

ASSET_DIR = Path(__file__).parent / "assets"
CACHE_FILE = ASSET_DIR / "milkyway.jpg"

URLS = [
    "https://cdn.eso.org/images/large/eso0932a.jpg",
    "https://cdn.eso.org/images/screen/eso0932a.jpg",
]


def get_background(max_width=4096):
    """Returns an RGB PIL image (equirectangular panorama)."""
    if CACHE_FILE.exists():
        try:
            img = Image.open(CACHE_FILE).convert("RGB")
            return _limit(img, max_width)
        except Exception:
            CACHE_FILE.unlink(missing_ok=True)

    ASSET_DIR.mkdir(exist_ok=True)
    contexts = [_ssl_context(verified=True), _ssl_context(verified=False)]
    for ssl_ctx in contexts:
        for url in URLS:
            try:
                print(f"[assets] downloading milky way panorama: {url}")
                req = urllib.request.Request(
                    url, headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(req, timeout=30,
                                            context=ssl_ctx) as r:
                    data = r.read()
                CACHE_FILE.write_bytes(data)
                img = Image.open(CACHE_FILE).convert("RGB")
                print(f"[assets] cached -> {CACHE_FILE} "
                      f"({img.size[0]}x{img.size[1]})")
                return _limit(img, max_width)
            except Exception as e:
                print(f"[assets] download failed ({e}); trying next source",
                      file=sys.stderr)

    print("[assets] all downloads failed - generating procedural starfield")
    return procedural_sky()


def _ssl_context(verified=True):
    if not verified:
        # Last-resort fallback for machines with a broken local cert store.
        # The asset is a public image; integrity is non-critical.
        ctx = ssl.create_default_context()
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_NONE
        return ctx
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return ssl.create_default_context()


def _limit(img, max_width):
    if img.size[0] > max_width:
        img = img.resize((max_width, max_width // 2), Image.LANCZOS)
    return img


# --------------------------------------------------------------------------
def _fractal_noise(w, h, octaves=5, seed=7):
    """Cheap fractal noise via upsampled random grids (no scipy needed)."""
    rng = np.random.default_rng(seed)
    out = np.zeros((h, w), dtype=np.float32)
    amp, total = 1.0, 0.0
    for o in range(octaves):
        gw, gh = max(2, w >> (octaves - o + 2)), max(2, h >> (octaves - o + 2))
        layer = Image.fromarray(
            (rng.random((gh, gw)) * 255).astype(np.uint8), "L"
        ).resize((w, h), Image.BICUBIC)
        out += amp * (np.asarray(layer, dtype=np.float32) / 255.0)
        total += amp
        amp *= 0.55
    return out / total


def procedural_sky(w=4096, h=2048, seed=42):
    rng = np.random.default_rng(seed)
    img = np.zeros((h, w, 3), dtype=np.float32)

    # -- galactic band: soft glow along the equator with nebular structure --
    yy = (np.arange(h, dtype=np.float32)[:, None] - h / 2) / h
    wobble = (_fractal_noise(w, 1, 4, seed + 1)[0] - 0.5) * 0.22
    band = np.exp(-((yy - wobble[None, :]) / 0.075) ** 2)
    neb = _fractal_noise(w, h, 6, seed + 2) ** 2.2
    dust = _fractal_noise(w, h, 5, seed + 3)
    band *= 0.5 + 1.4 * neb
    band *= np.clip(1.25 - 1.5 * dust ** 3, 0.15, 1.25)   # dark dust lanes
    img[..., 0] += band * 0.20
    img[..., 1] += band * 0.18
    img[..., 2] += band * 0.22

    # -- stars: power-law brightness, blackbody-ish colors ------------------
    n_stars = 60000
    xs = rng.integers(0, w, n_stars)
    # denser toward the band
    ys = np.clip((rng.normal(0.5, 0.22, n_stars) * h).astype(int), 0, h - 1)
    mag = rng.power(8.0, n_stars)                     # most stars dim
    bright = (1.0 - mag) ** 6 * 6.0 + 0.02
    temp = rng.uniform(0.0, 1.0, n_stars)
    cr = 0.7 + 0.5 * temp
    cb = 1.2 - 0.5 * temp
    img[ys, xs, 0] += bright * cr
    img[ys, xs, 1] += bright * (0.85 + 0.15 * temp)
    img[ys, xs, 2] += bright * cb

    out = Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8), "RGB")
    out = out.filter(ImageFilter.GaussianBlur(0.6))   # star PSF
    return out
