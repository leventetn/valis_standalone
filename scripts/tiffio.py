"""Write a pyramid OME-TIFF that VALIS, QuPath and napari read, without the whole image having to fit in memory."""
import numpy as np
import tifffile


def halve(image, strip=512):
    """Half-size copy by averaging 2 x 2 pixels, `strip` output rows at a time, so a memmap is never read whole and the
    float copy stays small. image: (y, x, samples) RGB or (channels, y, x); returns the same layout."""
    rgb = image.ndim == 3 and image.shape[-1] in (3, 4)
    yxc = image if rgb else image.transpose(1, 2, 0)  # (y, x, channels) view either way
    y, x, c = yxc.shape[0] // 2, yxc.shape[1] // 2, yxc.shape[2]
    out = np.empty((y, x, c), image.dtype) if rgb else np.empty((c, y, x), image.dtype).transpose(1, 2, 0)
    for r in range(0, y, strip):
        b = np.asarray(yxc[2 * r:2 * min(r + strip, y), :2 * x], dtype=np.float32)  # sums of 4 uint16 values are exact in float32
        out[r:r + strip] = np.rint((b[0::2, 0::2] + b[0::2, 1::2] + b[1::2, 0::2] + b[1::2, 1::2]) / 4)
    return out if rgb else out.transpose(2, 0, 1)


def write_pyramid(file, image, um_per_px, channel_names=None, smallest_px=1500):
    """image: RGB (y, x, 3) uint8, or channels (c, y, x); a numpy array or a numpy memmap.
    Memory: the reduced levels (1/3 of the image) plus one strip."""
    rgb = channel_names is None
    levels = []
    last = image
    while max(last.shape[:2] if rgb else last.shape[-2:]) > smallest_px:
        last = halve(last)
        levels.append(last)
    metadata = {"PhysicalSizeX": um_per_px, "PhysicalSizeXUnit": "µm", "PhysicalSizeY": um_per_px, "PhysicalSizeYUnit": "µm"}
    metadata.update({"axes": "YXS"} if rgb else {"axes": "CYX", "Channel": {"Name": list(channel_names)}})
    options = dict(photometric="rgb" if rgb else "minisblack", tile=(512, 512), compression="zlib")
    with tifffile.TiffWriter(file, bigtiff=True, ome=True) as tif:
        tif.write(image, subifds=len(levels), metadata=metadata, **options)
        for level in levels:
            tif.write(level, subfiletype=1, **options)
