import os

import numpy as np
import imageio.v2 as imageio
from numpy.lib.stride_tricks import sliding_window_view
from PySide6.QtWidgets import (QWidget, QVBoxLayout, QLabel, QPushButton, QComboBox,
                               QStackedWidget, QDoubleSpinBox, QSpinBox)
from PySide6.QtCore import Signal

from modules.i_image_module import IImageModule


# =====================================================================
#  Image processing algorithms (NumPy only)
# =====================================================================

# ---------- helpers ---------------------------------------------------

def _to_float255(img):
    """Return (float64 copy of img scaled to [0, 255], restore function).

    `restore(out)` clips to [0, 255], undoes the scaling and casts back to the
    original dtype, so the module works for uint8, uint16 or float images.
    """
    dtype = img.dtype
    f = img.astype(np.float64)
    if np.issubdtype(dtype, np.integer):
        scale = 255.0 / np.iinfo(dtype).max
    elif f.size and f.max() <= 1.0:
        scale = 255.0
    else:
        scale = 1.0
    f = f * scale

    def restore(out):
        out = np.clip(out, 0, 255) / scale
        if np.issubdtype(dtype, np.integer):
            out = np.rint(out)
        return out.astype(dtype)

    return f, restore


def _is_color(img):
    return img.ndim == 3 and img.shape[2] in (3, 4)


def _luminance(img):
    """ITU-R BT.601 luma of an RGB(A) image."""
    return img[..., :3] @ np.array([0.299, 0.587, 0.114])


def _on_luminance(img, fn):
    """Apply a grey-level function `fn` to a grayscale image, or to the
    luminance of a colour image (the colours are kept, alpha is untouched)."""
    if not _is_color(img):
        return fn(img)
    y = _luminance(img)
    new_y = fn(y)
    out = img.copy()
    out[..., :3] += (new_y - y)[..., None]   # shift R, G, B by the luminance change
    return out


def _per_channel(img, fn):
    """Apply a 2D function to every colour channel (alpha untouched)."""
    if not _is_color(img):
        return fn(img)
    out = img.copy()
    for c in range(3):
        out[..., c] = fn(img[..., c])
    return out


def _to_gray(img):
    return _luminance(img) if _is_color(img) else img


def _gaussian_kernel_1d(sigma):
    radius = max(1, int(np.ceil(3 * sigma)))
    x = np.arange(-radius, radius + 1)
    k = np.exp(-(x ** 2) / (2 * sigma ** 2))
    return k / k.sum()


def _convolve1d(img, kernel, axis):
    """1D convolution along `axis` (symmetric kernel, reflected borders)."""
    r = len(kernel) // 2
    pad = [(0, 0)] * img.ndim
    pad[axis] = (r, r)
    padded = np.pad(img, pad, mode="reflect")
    n = img.shape[axis]
    out = np.zeros(img.shape, dtype=np.float64)
    for i, w in enumerate(kernel):
        sl = [slice(None)] * img.ndim
        sl[axis] = slice(i, i + n)
        out += w * padded[tuple(sl)]
    return out


def gaussian_blur(gray, sigma):
    """Separable Gaussian blur: a 1D pass along rows, then along columns."""
    k = _gaussian_kernel_1d(sigma)
    return _convolve1d(_convolve1d(gray, k, axis=0), k, axis=1)


# ---------- 1. Histogram equalization ---------------------------------

def equalize_histogram(gray):
    """Classic global histogram equalization.

    new_level = round( (CDF(level) - CDF_min) / (N - CDF_min) * 255 )
    The cumulative distribution function (CDF) of the grey levels is used as
    the intensity mapping, which spreads the used levels over the full range.
    """
    u8 = np.clip(np.rint(gray), 0, 255).astype(np.uint8)
    hist = np.bincount(u8.ravel(), minlength=256)
    cdf = np.cumsum(hist)
    cdf_min = cdf[hist > 0][0]
    n = u8.size
    if n == cdf_min:               # flat image, nothing to equalize
        return gray
    lut = np.rint((cdf - cdf_min) / (n - cdf_min) * 255)
    return np.clip(lut, 0, 255)[u8]


# ---------- 2. CLAHE --------------------------------------------------

def clahe(gray, tiles=8, clip_limit=3.0):
    """Contrast Limited Adaptive Histogram Equalization.

    1. Split the image into tiles x tiles blocks.
    2. For each block compute a histogram, clip it at `clip_limit` times the
       average bin height and redistribute the clipped pixels evenly
       (this limits noise amplification in flat regions).
    3. Turn every clipped histogram into a look-up table (its CDF).
    4. Each pixel is mapped by bilinear interpolation between the LUTs of the
       four nearest block centres, which removes visible block borders.
    """
    u8 = np.clip(np.rint(gray), 0, 255).astype(np.uint8)
    H, W = u8.shape
    ny = nx = max(1, int(tiles))
    th, tw = int(np.ceil(H / ny)), int(np.ceil(W / nx))
    padded = np.pad(u8, ((0, th * ny - H), (0, tw * nx - W)), mode="reflect")

    luts = np.empty((ny, nx, 256))
    for i in range(ny):
        for j in range(nx):
            tile = padded[i * th:(i + 1) * th, j * tw:(j + 1) * tw]
            hist = np.bincount(tile.ravel(), minlength=256).astype(np.float64)
            limit = max(1.0, clip_limit * tile.size / 256.0)
            excess = np.maximum(hist - limit, 0).sum()
            hist = np.minimum(hist, limit) + excess / 256.0
            cdf = np.cumsum(hist)
            luts[i, j] = cdf / cdf[-1] * 255.0

    # coordinates of every pixel measured in "tile-centre" units
    ys = (np.arange(H) + 0.5) / th - 0.5
    xs = (np.arange(W) + 0.5) / tw - 0.5
    y0, x0 = np.floor(ys).astype(int), np.floor(xs).astype(int)
    wy, wx = (ys - y0)[:, None], (xs - x0)[None, :]
    y1c, x1c = np.clip(y0 + 1, 0, ny - 1)[:, None], np.clip(x0 + 1, 0, nx - 1)[None, :]
    y0c, x0c = np.clip(y0, 0, ny - 1)[:, None], np.clip(x0, 0, nx - 1)[None, :]

    a = luts[y0c, x0c, u8]
    b = luts[y0c, x1c, u8]
    c = luts[y1c, x0c, u8]
    d = luts[y1c, x1c, u8]
    return (1 - wy) * ((1 - wx) * a + wx * b) + wy * ((1 - wx) * c + wx * d)


# ---------- 3. Unsharp mask -------------------------------------------

def unsharp_mask(gray, sigma=1.5, amount=1.0, threshold=0.0):
    """Sharpen by adding back the high-frequency detail:
    out = img + amount * (img - gaussian_blur(img)).
    Differences smaller than `threshold` are ignored, so noise in flat areas
    is not amplified."""
    detail = gray - gaussian_blur(gray, sigma)
    if threshold > 0:
        detail = np.where(np.abs(detail) >= threshold, detail, 0.0)
    return gray + amount * detail


# ---------- 4. Median filter ------------------------------------------

def median_filter(channel, size=3):
    """size x size median filter. Non-linear: every pixel is replaced by the
    median of its neighbourhood, which removes salt & pepper noise while
    keeping edges sharp (unlike a mean/Gaussian blur)."""
    size = max(1, int(size))
    r = size // 2
    padded = np.pad(channel, r, mode="reflect")
    H, W = channel.shape
    mid = size * size // 2
    out = np.empty((H, W), dtype=np.float64)
    rows = max(1, 2_000_000 // (W * size * size))   # process in strips to save memory
    for y0 in range(0, H, rows):
        y1 = min(H, y0 + rows)
        windows = sliding_window_view(padded[y0:y1 + 2 * r], (size, size))
        flat = windows.reshape(y1 - y0, W, -1)
        out[y0:y1] = np.partition(flat, mid, axis=-1)[..., mid]
    return out


# ---------- 5. Sobel edge detection -----------------------------------

def sobel_edges(gray, threshold=0.0):
    """Gradient magnitude sqrt(Gx^2 + Gy^2) with the 3x3 Sobel kernels
        Gx = [[-1 0 1],[-2 0 2],[-1 0 1]]   Gy = Gx transposed.
    Result is scaled to [0, 255]; magnitudes below `threshold` are set to 0."""
    H, W = gray.shape
    p = np.pad(gray, 1, mode="reflect")

    def s(dy, dx):                       # neighbour at offset (dy, dx)
        return p[1 + dy:1 + dy + H, 1 + dx:1 + dx + W]

    gx = (s(-1, 1) + 2 * s(0, 1) + s(1, 1)) - (s(-1, -1) + 2 * s(0, -1) + s(1, -1))
    gy = (s(1, -1) + 2 * s(1, 0) + s(1, 1)) - (s(-1, -1) + 2 * s(-1, 0) + s(-1, 1))
    mag = np.hypot(gx, gy)
    if mag.max() > 0:
        mag = mag / mag.max() * 255.0
    if threshold > 0:
        mag = np.where(mag >= threshold, mag, 0.0)
    return mag


# ---------- 6. Floyd-Steinberg dithering ------------------------------

def floyd_steinberg(gray, levels=2):
    """Quantise to `levels` grey levels and push the quantisation error of
    every pixel onto its unvisited neighbours:
            x    7/16
      3/16 5/16  1/16
    The result looks like it has many more grey levels than it really has."""
    levels = max(2, int(levels))
    step = 255.0 / (levels - 1)
    a = gray.astype(np.float64).tolist()      # python lists: much faster than ndarray indexing in a loop
    H, W = len(a), len(a[0])
    for y in range(H):
        row = a[y]
        nxt = a[y + 1] if y + 1 < H else None
        for x in range(W):
            old = row[x]
            new = min(max(round(old / step) * step, 0.0), 255.0)
            row[x] = new
            err = old - new
            if x + 1 < W:
                row[x + 1] += err * 0.4375
            if nxt is not None:
                if x > 0:
                    nxt[x - 1] += err * 0.1875
                nxt[x] += err * 0.3125
                if x + 1 < W:
                    nxt[x + 1] += err * 0.0625
    return np.array(a)


# =====================================================================
#  Astronomy operations (James Webb Space Telescope images)
# =====================================================================

# ---------- 7. Asinh stretch ------------------------------------------

def asinh_stretch(img, stretch=10.0, black_pct=1.0, white_pct=99.8):
    """Non-linear arcsinh stretch, the standard way to display telescope data.

    Raw astronomical images contain a few extremely bright stars and a lot of
    faint gas. A linear display shows only the stars; asinh behaves like a
    straight line for dark pixels (keeping the noise floor honest) and like a
    logarithm for bright ones, so faint structure becomes visible without
    saturating the stars.
        out = asinh(stretch * x) / asinh(stretch),  x = (img - black) / (white - black)
    For colour images the same factor is applied to R, G and B (Lupton
    method), so the colours are preserved instead of washing out.
    """
    y = _luminance(img) if _is_color(img) else img
    lo, hi = np.percentile(y, [black_pct, white_pct])
    if hi <= lo:
        return img
    yn = np.clip((y - lo) / (hi - lo), 1e-6, 1.0)
    ratio = np.arcsinh(stretch * yn) / (np.arcsinh(stretch) * yn)
    cn = (img - lo) / (hi - lo)
    if _is_color(img):
        ratio = ratio[..., None]
    return np.clip(cn * ratio, 0.0, 1.0) * 255.0


# ---------- 8. Background removal -------------------------------------

def _resize_bilinear(a, H, W):
    h, w = a.shape
    ys, xs = np.linspace(0, h - 1, H), np.linspace(0, w - 1, W)
    y0, x0 = np.floor(ys).astype(int), np.floor(xs).astype(int)
    y1, x1 = np.minimum(y0 + 1, h - 1), np.minimum(x0 + 1, w - 1)
    wy, wx = (ys - y0)[:, None], (xs - x0)[None, :]
    return ((1 - wy) * ((1 - wx) * a[y0][:, x0] + wx * a[y0][:, x1])
            + wy * ((1 - wx) * a[y1][:, x0] + wx * a[y1][:, x1]))


def estimate_background(gray, sigma=40.0, iterations=3):
    """Smooth estimate of the sky background / gradient.

    The image is block-averaged (fast), blurred with a wide Gaussian, and
    bright pixels (stars, galaxies) are clipped down to background + 1 sigma
    after each round, so they stop pulling the estimate upwards. The result
    is scaled back to full size with bilinear interpolation.
    """
    H, W = gray.shape
    f = max(1, min(int(sigma // 4), H, W))
    h, w = H // f, W // f
    work = gray[:h * f, :w * f].reshape(h, f, w, f).mean(axis=(1, 3))
    s_small = max(0.5, sigma / f)
    for _ in range(iterations):
        bg = gaussian_blur(work, s_small)
        resid = work - bg
        noise = 1.4826 * np.median(np.abs(resid - np.median(resid)))   # robust std (MAD)
        work = np.minimum(work, bg + noise)
    return _resize_bilinear(gaussian_blur(work, s_small), H, W)


def remove_background(channel, sigma=40.0, pedestal=10.0):
    return channel - estimate_background(channel, sigma) + pedestal


# ---------- 9. Star detection -----------------------------------------

def detect_stars(gray, sensitivity=8.0, window=5, max_stars=3000):
    """Find point sources with a difference-of-Gaussians (DoG) blob detector.

    DoG = blur(sigma 1) - blur(sigma 4) keeps small bright blobs (stars) and
    removes smooth structure (sky, nebula, galaxy glow). A pixel is a star if
    it is a local maximum of the DoG in a window x window neighbourhood and
    its DoG value exceeds `sensitivity` times the robust noise level (MAD) of
    the DoG image. Close duplicates (e.g. saturated cores) are merged by
    greedy non-maximum suppression. Returns a list of (y, x), brightest first."""
    H, W = gray.shape
    dog = gaussian_blur(gray, 1.0) - gaussian_blur(gray, 4.0)
    noise = 1.4826 * np.median(np.abs(dog - np.median(dog)))
    thresh = max(sensitivity * noise, 4.0)
    r = window // 2
    p = np.pad(dog, r, mode="constant", constant_values=-np.inf)
    is_peak = dog > thresh
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            if dy or dx:
                is_peak &= dog >= p[r + dy:r + dy + H, r + dx:r + dx + W]
    ys, xs = np.nonzero(is_peak)
    order = np.argsort(-dog[ys, xs])
    taken = np.zeros((H, W), dtype=bool)
    stars = []
    for i in order:
        y, x = int(ys[i]), int(xs[i])
        if taken[y, x]:
            continue
        taken[max(0, y - window):y + window + 1, max(0, x - window):x + window + 1] = True
        stars.append((y, x))
        if len(stars) >= max_stars:
            break
    return stars


def draw_rings(img, stars, radius=8):
    """Draw a one-pixel ring around every star (red on colour, white on grey)."""
    out = img.copy()
    H, W = img.shape[:2]
    yy, xx = np.mgrid[-radius - 1:radius + 2, -radius - 1:radius + 2]
    ring = np.abs(np.hypot(yy, xx) - radius) < 0.8
    oy, ox = yy[ring], xx[ring]
    colour = np.array([255.0, 60.0, 60.0]) if _is_color(img) else 255.0
    for y, x in stars:
        iy, ix = y + oy, x + ox
        ok = (iy >= 0) & (iy < H) & (ix >= 0) & (ix < W)
        if _is_color(img):
            out[iy[ok], ix[ok], :3] = colour
        else:
            out[iy[ok], ix[ok]] = colour
    return out


# =====================================================================
#  Parameter widgets
# =====================================================================

class BaseParamsWidget(QWidget):
    """Base class for parameter widgets to ensure a consistent interface."""
    def get_params(self) -> dict:
        raise NotImplementedError


def _double_spin(layout, label, lo, hi, value, step=0.1, decimals=2):
    layout.addWidget(QLabel(label))
    box = QDoubleSpinBox()
    box.setDecimals(decimals)
    box.setMinimum(lo)
    box.setMaximum(hi)
    box.setValue(value)
    box.setSingleStep(step)
    layout.addWidget(box)
    return box


def _int_spin(layout, label, lo, hi, value, step=1):
    layout.addWidget(QLabel(label))
    box = QSpinBox()
    box.setMinimum(lo)
    box.setMaximum(hi)
    box.setValue(value)
    box.setSingleStep(step)
    layout.addWidget(box)
    return box


class NoParamsWidget(BaseParamsWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        label = QLabel("This operation has no parameters.")
        label.setStyleSheet("font-style: italic; color: gray;")
        layout.addWidget(label)
        layout.addStretch()

    def get_params(self) -> dict:
        return {}


class ClaheParamsWidget(BaseParamsWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.tiles = _int_spin(layout, "Tiles per side (grid size):", 2, 32, 8)
        self.clip = _double_spin(layout, "Clip limit (higher = more contrast):", 1.0, 20.0, 3.0, 0.5, 1)
        layout.addStretch()

    def get_params(self) -> dict:
        return {'tiles': self.tiles.value(), 'clip_limit': self.clip.value()}


class UnsharpParamsWidget(BaseParamsWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.sigma = _double_spin(layout, "Blur sigma (detail size):", 0.1, 25.0, 1.5, 0.1, 1)
        self.amount = _double_spin(layout, "Amount (strength):", 0.0, 10.0, 1.0, 0.1, 2)
        self.threshold = _double_spin(layout, "Threshold (0-255, ignore small details):", 0.0, 255.0, 0.0, 1.0, 1)
        layout.addStretch()

    def get_params(self) -> dict:
        return {'sigma': self.sigma.value(), 'amount': self.amount.value(),
                'threshold': self.threshold.value()}


class MedianParamsWidget(BaseParamsWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.size = _int_spin(layout, "Window size (odd number):", 3, 15, 3, 2)
        layout.addStretch()

    def get_params(self) -> dict:
        size = self.size.value()
        if size % 2 == 0:       # a median window must have an odd size
            size += 1
        return {'size': size}


class SobelParamsWidget(BaseParamsWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.threshold = _double_spin(layout, "Threshold (0 = keep all edges):", 0.0, 255.0, 0.0, 5.0, 1)
        layout.addStretch()

    def get_params(self) -> dict:
        return {'threshold': self.threshold.value()}


class DitherParamsWidget(BaseParamsWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.levels = _int_spin(layout, "Grey levels (2 = black & white):", 2, 16, 2)
        layout.addStretch()

    def get_params(self) -> dict:
        return {'levels': self.levels.value()}


class AsinhParamsWidget(BaseParamsWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.stretch = _double_spin(layout, "Stretch (higher = reveals fainter detail):", 0.5, 1000.0, 10.0, 5.0, 1)
        self.black = _double_spin(layout, "Black point percentile:", 0.0, 50.0, 1.0, 0.5, 1)
        self.white = _double_spin(layout, "White point percentile:", 50.0, 100.0, 99.8, 0.1, 1)
        layout.addStretch()

    def get_params(self) -> dict:
        return {'stretch': self.stretch.value(), 'black_pct': self.black.value(),
                'white_pct': self.white.value()}


class BackgroundParamsWidget(BaseParamsWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.sigma = _double_spin(layout, "Smoothness (larger = smoother background):", 8.0, 300.0, 40.0, 5.0, 0)
        self.pedestal = _double_spin(layout, "Pedestal (brightness added back):", 0.0, 100.0, 10.0, 5.0, 0)
        layout.addStretch()

    def get_params(self) -> dict:
        return {'sigma': self.sigma.value(), 'pedestal': self.pedestal.value()}


class StarsParamsWidget(BaseParamsWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.sensitivity = _double_spin(layout, "Detection threshold (noise sigmas):", 2.0, 100.0, 15.0, 1.0, 1)
        self.radius = _int_spin(layout, "Ring radius (pixels):", 3, 40, 8)
        layout.addStretch()

    def get_params(self) -> dict:
        return {'sensitivity': self.sensitivity.value(), 'radius': self.radius.value()}


# =====================================================================
#  Control panel
# =====================================================================

class AyaanObeidControlsWidget(QWidget):
    # Signal to request processing from the module manager
    process_requested = Signal(dict)

    def __init__(self, module_manager, parent=None):
        super().__init__(parent)
        self.module_manager = module_manager
        self.param_widgets = {}
        self.setup_ui()

    def setup_ui(self):
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("<h3>Control Panel</h3>"))

        layout.addWidget(QLabel("Operation:"))
        self.operation_selector = QComboBox()
        layout.addWidget(self.operation_selector)

        # Stacked widget to hold the parameter UIs
        self.params_stack = QStackedWidget()
        layout.addWidget(self.params_stack)

        operations = {
            "Histogram Equalization": NoParamsWidget,
            "CLAHE (Adaptive Equalization)": ClaheParamsWidget,
            "Unsharp Mask": UnsharpParamsWidget,
            "Median Filter": MedianParamsWidget,
            "Sobel Edge Detection": SobelParamsWidget,
            "Floyd-Steinberg Dithering": DitherParamsWidget,
            "Webb: Asinh Stretch": AsinhParamsWidget,
            "Webb: Background Removal": BackgroundParamsWidget,
            "Webb: Star Detection": StarsParamsWidget,
        }

        for name, widget_class in operations.items():
            widget = widget_class()
            self.params_stack.addWidget(widget)
            self.param_widgets[name] = widget
            self.operation_selector.addItem(name)

        self.apply_button = QPushButton("Apply Processing")
        layout.addWidget(self.apply_button)

        self.apply_button.clicked.connect(self._on_apply_clicked)
        self.operation_selector.currentTextChanged.connect(self._on_operation_changed)

    def _on_apply_clicked(self):
        operation_name = self.operation_selector.currentText()
        params = self.param_widgets[operation_name].get_params()
        params['operation'] = operation_name
        self.process_requested.emit(params)

    def _on_operation_changed(self, operation_name: str):
        if operation_name in self.param_widgets:
            self.params_stack.setCurrentWidget(self.param_widgets[operation_name])


# =====================================================================
#  The module itself
# =====================================================================

class AyaanObeidImageModule(IImageModule):
    def __init__(self):
        super().__init__()
        self._controls_widget = None

    def get_name(self) -> str:
        return "Ayaan Obeid"

    def get_supported_formats(self) -> list[str]:
        return ["png", "jpg", "jpeg", "bmp", "gif", "tif", "tiff"]

    def create_control_widget(self, parent=None, module_manager=None) -> QWidget:
        if self._controls_widget is None:
            self._controls_widget = AyaanObeidControlsWidget(module_manager, parent)
            self._controls_widget.process_requested.connect(self._handle_processing_request)
        return self._controls_widget

    def _handle_processing_request(self, params: dict):
        if self._controls_widget and self._controls_widget.module_manager:
            self._controls_widget.module_manager.apply_processing_to_current_image(params)

    def load_image(self, file_path: str):
        try:
            image_data = np.asarray(imageio.imread(file_path))
            if image_data.ndim == 3 and image_data.shape[0] == 1:
                image_data = image_data[0]
            # The app re-uses one napari layer for every image. napari breaks if that
            # layer switches between colour (H,W,3) and grayscale (H,W) data, so
            # grayscale images are always handed to the viewer as 3 identical channels.
            if image_data.ndim == 2:
                image_data = np.stack([image_data] * 3, axis=-1)
            elif image_data.ndim == 3 and image_data.shape[2] == 2:      # grey + alpha
                image_data = np.stack([image_data[..., 0]] * 3, axis=-1)
            elif image_data.ndim != 3:
                print(f"Warning: Unexpected image dimensions {image_data.shape}")
            metadata = {'name': os.path.basename(file_path)}
            return True, image_data, metadata, None   # session id generated by the store
        except Exception as e:
            print(f"Error loading image {file_path}: {e}")
            return False, None, {}, None

    def process_image(self, image_data: np.ndarray, metadata: dict, params: dict) -> np.ndarray:
        operation = params.get('operation')

        # Accept (1, H, W) stacks as used by the sample module
        squeezed = image_data.ndim == 3 and image_data.shape[0] == 1
        img_in = image_data[0] if squeezed else image_data

        img, restore = _to_float255(img_in)

        if operation == "Histogram Equalization":
            out = _on_luminance(img, equalize_histogram)

        elif operation == "CLAHE (Adaptive Equalization)":
            tiles = params.get('tiles', 8)
            clip_limit = params.get('clip_limit', 3.0)
            out = _on_luminance(img, lambda g: clahe(g, tiles, clip_limit))

        elif operation == "Unsharp Mask":
            sigma = params.get('sigma', 1.5)
            amount = params.get('amount', 1.0)
            threshold = params.get('threshold', 0.0)
            out = _per_channel(img, lambda c: unsharp_mask(c, sigma, amount, threshold))

        elif operation == "Median Filter":
            size = params.get('size', 3)
            out = _per_channel(img, lambda c: median_filter(c, size))

        elif operation == "Sobel Edge Detection":
            out = sobel_edges(_to_gray(img), params.get('threshold', 0.0))

        elif operation == "Floyd-Steinberg Dithering":
            out = floyd_steinberg(_to_gray(img), params.get('levels', 2))

        elif operation == "Webb: Asinh Stretch":
            out = asinh_stretch(img, params.get('stretch', 10.0),
                                params.get('black_pct', 1.0), params.get('white_pct', 99.8))

        elif operation == "Webb: Background Removal":
            sigma = params.get('sigma', 40.0)
            pedestal = params.get('pedestal', 10.0)
            out = _per_channel(img, lambda c: remove_background(c, sigma, pedestal))

        elif operation == "Webb: Star Detection":
            stars = detect_stars(_to_gray(img), params.get("sensitivity", 15.0))
            print(f"Star detection: {len(stars)} stars found")
            out = draw_rings(img, stars, params.get('radius', 8))

        else:
            return image_data.copy()

        result = restore(out)
        # Keep colour images colour (3 channels) so the viewer layer never changes type
        if _is_color(img_in) and result.ndim == 2:
            result = np.repeat(result[..., None], 3, axis=-1)
        return result[np.newaxis] if squeezed and result.ndim == 2 else result