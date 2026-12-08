"""Read the images of a run at a chosen resolution. Every step uses these conventions:

    µm = full-resolution pixel index x um_per_px              0 at the centre of the top-left pixel
    an image area-averaged onto a grid of grid_um µm per pixel, starting at the top-left edge,
    has its pixel j centred at  µm = (j + 0.5) x grid_um - um_per_px / 2
    QuPath (and SpatialData) coordinates are pixel edges: µm = x x um_per_px - um_per_px / 2
A frame with "polygons" (with_polygons) is read blank outside them: white (brightfield) or 0.
"""
import json
from pathlib import Path

import cv2
import numpy as np

from polygon import blank


def frame(run_dir, name):
    return json.loads((Path(run_dir) / "inputs" / f"{name}.json").read_text())


def with_polygons(frame, shapes):
    """The frame, read blank outside shapes by read() and region() (polygon.of_moving); shapes None: the frame itself."""
    return frame if shapes is None else {**frame, "polygons": shapes}


def outside_polygons(frame, pixels, px_to_um):
    return blank(pixels, frame["polygons"], px_to_um, 255 if frame["kind"] == "brightfield" else 0) if frame.get("polygons") else pixels


def grid_to_um(grid_um, um_per_px):
    """3 x 3 matrix: pixel of a grid_um grid -> µm."""
    offset = grid_um / 2 - um_per_px / 2
    return np.array([[grid_um, 0, offset], [0, grid_um, offset], [0, 0, 1.0]])


def levels(frame):
    """(width, height) of every pyramid level, and a function that reads level k as RGB (y, x, 3) or channel (y, x)."""
    path = frame["image"]
    if frame["reader"].startswith("svs"):
        import pyvips
        count = int(pyvips.Image.new_from_file(path).get("openslide.level-count"))
        slides = [pyvips.Image.new_from_file(path, level=k) for k in range(count)]
        read = lambda k: np.ndarray((slides[k].height, slides[k].width, slides[k].bands), np.uint8, slides[k].write_to_memory())[..., :3]
        return [(s.width, s.height) for s in slides], read
    import tifffile
    with tifffile.TiffFile(path) as tif:
        shapes = [level.shape for level in tif.series[0].levels]
    rgb = frame["kind"] == "brightfield"
    sizes = [(s[1], s[0]) if rgb else (s[-1], s[-2]) for s in shapes]

    def read(k):
        with tifffile.TiffFile(path) as tif:
            level = tif.series[0].levels[k]
            return level.asarray() if rgb else level.pages[frame["channel_index"]].asarray()
    return sizes, read


def region(frame, x0, y0, width, height):
    """Full-resolution pixels [y0:y0+height, x0:x0+width]: RGB (h, w, 3) or the registration channel (h, w)."""
    import pyvips
    page = {} if frame["kind"] == "brightfield" or frame["reader"].startswith("svs") else {"page": frame.get("channel_index", 0)}
    image = pyvips.Image.new_from_file(frame["image"], **page)
    x0, y0 = max(int(x0), 0), max(int(y0), 0)
    width, height = min(int(width), image.width - x0), min(int(height), image.height - y0)
    if width <= 0 or height <= 0:
        return None, (x0, y0)
    crop = image.crop(x0, y0, width, height)
    dtype = {"uchar": np.uint8, "ushort": np.uint16}[crop.format]
    pixels = np.ndarray((height, width, crop.bands), dtype, crop.write_to_memory())
    pixels = pixels[..., :3] if frame["kind"] == "brightfield" else pixels[..., 0]
    u = frame["um_per_px"]
    return outside_polygons(frame, pixels, np.array([[u, 0, x0 * u], [0, u, y0 * u], [0, 0, 1.0]])), (x0, y0)


def read(frame, grid_um):
    """The whole image on a grid of grid_um µm per pixel, from the finest pyramid level that is not finer than needed."""
    sizes, read_level = levels(frame)
    downsample = [sizes[0][0] / width for width, _ in sizes]
    k = max(i for i, d in enumerate(downsample) if d * frame["um_per_px"] <= grid_um * 1.001)
    image = read_level(k)
    factor = downsample[k] * frame["um_per_px"] / grid_um
    image = cv2.resize(image, None, fx=factor, fy=factor, interpolation=cv2.INTER_AREA)
    return outside_polygons(frame, image, grid_to_um(grid_um, frame["um_per_px"]))


def match_template(image, template):
    """cv2.matchTemplate TM_CCOEFF_NORMED, -1 where the image window is (nearly) constant. There the score is 0 / 0, and
    OpenCV returns rounding noise: exactly 0 on the laptop, up to 1.0 on the cluster's x86 nodes (Orion CRC10: every
    orientation scored 1.0 in the zero padding). Nearly constant: below 0.1 of the whole image's standard deviation."""
    scores = cv2.matchTemplate(image, template, cv2.TM_CCOEFF_NORMED)
    h, w = template.shape
    sums = cv2.integral2(image, sdepth=cv2.CV_64F, sqdepth=cv2.CV_64F)
    window = [s[h:, w:] - s[:-h, w:] - s[h:, :-w] + s[:-h, :-w] for s in sums]
    std = np.sqrt(np.maximum(window[1] / (h * w) - (window[0] / (h * w)) ** 2, 0))
    scores[std < 0.1 * image.std()] = -1
    return scores


def tissue(signal, grid_um):
    """Tissue mask from a nuclei signal on a grid_um grid: smoothed over ~50 µm, Otsu threshold, small holes closed."""
    smooth = cv2.GaussianBlur(signal, (0, 0), max(1.0, 50 / grid_um))
    _, mask = cv2.threshold((smooth * 255).astype(np.uint8), 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    size = int(max(3, 100 / grid_um)) | 1
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((size, size), np.uint8)).astype(bool)


def nuclei(image):
    """Nuclei signal between 0 and 1: hematoxylin of an RGB H&E (colour deconvolution), or the nuclear channel."""
    if image.ndim == 3:
        from skimage.color import rgb2hed
        signal = rgb2hed(image)[..., 0]
        low, high = np.percentile(signal, [5, 99.5])
    else:
        signal = image.astype(np.float32)
        low, high = 0, np.percentile(signal, 99.5)
    return np.clip((signal - low) / (high - low + 1e-12), 0, 1).astype(np.float32)


def glass_brightness(frame, grid_um=20.0):
    """Brightness (0-255) of the empty glass of an RGB brightfield scan: the 99th percentile of the mean RGB, without the
    pure white (255, 255, 255) a CZI stores where nothing was scanned. Stain deconvolution needs it: VALIS assumes 240,
    and a Zeiss H&E scan with glass at ~150 then counts its glass as stained tissue."""
    image = read(frame, grid_um)
    scanned = ~(image == 255).all(axis=-1)
    return float(np.percentile(image[scanned].mean(axis=-1), 99))


def hematoxylin(rgb, glass):
    """Hematoxylin optical density of RGB pixels (>= 0): OD = -ln(RGB / glass), projected with skimage's fixed H&E-DAB
    matrix. One matrix for every pixel, so the result does not depend on which other pixels are in the image or tile.
    valis.histo.hematoxylin, the definition its Hematoxylin processor registers on; imported here, so that importing
    images does not load VALIS and torch (place.py, qc.py, landmarks.py, step 5)."""
    from valis.histo import hematoxylin
    return hematoxylin(rgb, glass)


def stain_reference(frame, grid_um=20.0):
    """Glass brightness and the 99.5th percentile of hematoxylin over stained pixels (OD above 0.15 in every channel, as
    VALIS' Macenko step, and not near-black: scan border lines, pen), measured once on the whole slide."""
    glass = glass_brightness(frame, grid_um)
    image = read(frame, grid_um)
    od = -np.log(np.maximum(image.astype(np.float32), 1) / glass)
    stained = (od > 0.15).all(axis=-1) & (image.max(axis=-1) > 10)
    return glass, float(np.percentile(hematoxylin(image[stained], glass), 99.5))
