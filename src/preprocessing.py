"""Safe decoding of supported static images."""
import io
from PIL import Image, ImageOps, UnidentifiedImageError
from src.config import MAX_UPLOAD, MAX_PIXELS, MAX_DIMENSION

class ImageInputError(ValueError):
    pass

def decode_image(raw: bytes) -> Image.Image:
    if not raw or len(raw) > MAX_UPLOAD:
        raise ImageInputError("Image is empty or exceeds 8 MB.")
    try:
        with Image.open(io.BytesIO(raw)) as image:
            if image.format not in {"JPEG", "PNG", "WEBP"}:
                raise ImageInputError("Only JPEG, PNG and WebP images are supported.")
            if getattr(image, "n_frames", 1) != 1:
                raise ImageInputError("Animated images are not supported.")
            w, h = image.size
            if w*h > MAX_PIXELS or max(w,h) > MAX_DIMENSION:
                raise ImageInputError("Image exceeds 12 megapixels or 6000 pixels per side.")
            image.load()
            return ImageOps.exif_transpose(image).convert("RGB")
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise ImageInputError("Invalid or damaged image.") from exc
