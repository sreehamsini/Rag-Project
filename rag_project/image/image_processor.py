import os
import io
import base64
from typing import Dict, Any, Tuple, Optional
from PIL import Image

SUPPORTED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"}

def validate_image_magic_bytes(image_bytes: bytes) -> bool:
    """
    Validates image header bytes for JPEG, PNG, BMP, TIFF, WEBP.
    """
    if not image_bytes or len(image_bytes) < 4:
        return False
    # PNG: \x89PNG
    if image_bytes.startswith(b'\x89PNG'):
        return True
    # JPEG: \xff\xd8\xff
    if image_bytes.startswith(b'\xff\xd8\xff'):
        return True
    # GIF: GIF8
    if image_bytes.startswith(b'GIF8'):
        return True
    # BMP: BM
    if image_bytes.startswith(b'BM'):
        return True
    # TIFF: II*\x00 or MM\x00*
    if image_bytes.startswith(b'II*\x00') or image_bytes.startswith(b'MM\x00*'):
        return True
    # WEBP: RIFF....WEBP
    if image_bytes.startswith(b'RIFF') and len(image_bytes) >= 12 and image_bytes[8:12] == b'WEBP':
        return True
    return False

class ImageProcessor:
    def __init__(self, max_dimension: int = 2048, thumbnail_size: Tuple[int, int] = (256, 256)):
        self.max_dimension = max_dimension
        self.thumbnail_size = thumbnail_size

    def process_image(self, image_bytes: bytes, filename: str) -> Dict[str, Any]:
        """
        Validates, resizes to max 2048px (Item 6.7), and generates a 256x256 Base64 thumbnail (Item 6.2).
        """
        ext = os.path.splitext(filename)[-1].lower()
        if ext not in SUPPORTED_IMAGE_EXTENSIONS:
            raise ValueError(f"Unsupported image file extension: '{ext}'. Allowed: {SUPPORTED_IMAGE_EXTENSIONS}")

        if not validate_image_magic_bytes(image_bytes):
            raise ValueError(f"File '{filename}' failed image magic bytes validation.")

        image = Image.open(io.BytesIO(image_bytes))
        if image.mode in ("RGBA", "P"):
            image = image.convert("RGB")

        orig_w, orig_h = image.size

        # 6.7 Resize image to max 2048px while maintaining aspect ratio
        if orig_w > self.max_dimension or orig_h > self.max_dimension:
            ratio = min(self.max_dimension / orig_w, self.max_dimension / orig_h)
            new_w, new_h = int(orig_w * ratio), int(orig_h * ratio)
            image = image.resize((new_w, new_h), Image.Resampling.LANCZOS)
        else:
            new_w, new_h = orig_w, orig_h

        # Save processed image bytes
        processed_buf = io.BytesIO()
        image.save(processed_buf, format="JPEG", quality=90)
        processed_bytes = processed_buf.getvalue()

        # 6.2 Generate 256x256 Base64 thumbnail for UI preview
        thumb_img = image.copy()
        thumb_img.thumbnail(self.thumbnail_size, Image.Resampling.LANCZOS)
        thumb_buf = io.BytesIO()
        thumb_img.save(thumb_buf, format="JPEG", quality=80)
        thumb_b64 = base64.b64encode(thumb_buf.getvalue()).decode("utf-8")

        return {
            "processed_bytes": processed_bytes,
            "filename": filename,
            "width": new_w,
            "height": new_h,
            "orig_width": orig_w,
            "orig_height": orig_h,
            "thumbnail_b64": thumb_b64
        }
