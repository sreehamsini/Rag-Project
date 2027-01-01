import uuid
from datetime import datetime
from typing import Dict, Any, List, Optional
from .image_processor import ImageProcessor
from .ocr_engine import OCREngine
from .captioner import ImageCaptioner

class ImageStore:
    def __init__(self):
        self.processor = ImageProcessor()
        self.ocr_engine = OCREngine()
        self.captioner = ImageCaptioner()
        self.session_images: Dict[str, Dict[str, Any]] = {}

    def add_image(self, image_bytes: bytes, filename: str) -> Dict[str, Any]:
        """
        Processes uploaded image bytes, extracts OCR text, generates a caption,
        and returns an ImageContext dictionary adhering strictly to the schema.
        """
        # 1. Process & Resize (max 2048px, thumbnail 256x256)
        p_info = self.processor.process_image(image_bytes, filename)

        # 2. Extract OCR Text
        ocr_text = self.ocr_engine.extract_text(p_info["processed_bytes"])

        # 3. Generate Image Caption
        caption = self.captioner.generate_caption(p_info["processed_bytes"])

        # 4. Construct ImageContext schema dictionary
        image_id = str(uuid.uuid4())
        image_context = {
            "image_id": image_id,
            "filename": filename,
            "thumbnail_b64": p_info["thumbnail_b64"],
            "ocr_text": ocr_text,
            "caption": caption,
            "uploaded_at": datetime.now().isoformat(),
            "type": "image",
            "width": p_info["width"],
            "height": p_info["height"]
        }

        self.session_images[image_id] = image_context
        return image_context

    def get_image(self, image_id: str) -> Optional[Dict[str, Any]]:
        return self.session_images.get(image_id)

    def get_all_session_images(self) -> List[Dict[str, Any]]:
        return list(self.session_images.values())

    def clear(self):
        self.session_images.clear()
