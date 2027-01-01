from typing import List, Dict, Any, Optional
import os
import glob
import json
import hashlib
from pathlib import Path
from datetime import datetime

MAX_FILE_SIZE_BYTES = 50 * 1024 * 1024  # 50 MB

def validate_file_magic_bytes(file_path: str, ext: str) -> bool:
    """Validates file magic bytes to verify content matches extension."""
    if not os.path.exists(file_path):
        return False
    
    try:
        with open(file_path, 'rb') as f:
            header = f.read(16)
            
        if ext == '.pdf':
            return header.startswith(b'%PDF')
        elif ext in ['.docx', '.xlsx', '.pptx']:
            return header.startswith(b'PK\x03\x04')
        elif ext in ['.txt', '.md', '.csv', '.json', '.html', '.htm']:
            return b'\x00' not in header
        elif ext in ['.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp']:
            if __package__ and __package__.startswith("rag_project."):
                from ..image.image_processor import validate_image_magic_bytes
            else:
                from image.image_processor import validate_image_magic_bytes
            return validate_image_magic_bytes(header)
    except Exception:
        return False
        
    return True

def compute_content_hash(text: str) -> str:
    """Calculates SHA-256 hash of document text content."""
    return hashlib.sha256(text.encode('utf-8')).hexdigest()

def flatten_json(data: Any, prefix: str = "") -> Dict[str, Any]:
    """Recursively flattens nested JSON objects into dot-separated key paths."""
    items = {}
    if isinstance(data, dict):
        for k, v in data.items():
            new_key = f"{prefix}.{k}" if prefix else k
            if isinstance(v, (dict, list)):
                items.update(flatten_json(v, new_key))
            else:
                items[new_key] = v
    elif isinstance(data, list):
        for i, v in enumerate(data):
            new_key = f"{prefix}[{i}]"
            if isinstance(v, (dict, list)):
                items.update(flatten_json(v, new_key))
            else:
                items[new_key] = v
    else:
        items[prefix] = data
    return items

class Loader:
    def __init__(self):
        self.seen_content_hashes = set()

    def get_source_info(self, source: str) -> Dict[str, Any]:
        """Returns information about a source (file or directory)."""
        if os.path.isfile(source):
            return {"type": "file", "path": source, "size": os.path.getsize(source)}
        elif os.path.isdir(source):
            return {"type": "directory", "path": source, "file_count": len(self.get_all_files(source))}
        return {"type": "unknown", "path": source}

    def get_all_files(self, source: str) -> List[str]:
        """Recursively gets all supported files from a directory or a single file."""
        if os.path.isfile(source):
            return [source]
        
        supported_extensions = [
            '*.txt', '*.pdf', '*.csv', '*.xlsx', '*.docx', '*.md', '*.json', '*.html', '*.htm', '*.pptx',
            '*.jpg', '*.jpeg', '*.png', '*.bmp', '*.tiff', '*.webp'
        ]
        files = []
        for ext in supported_extensions:
            files.extend(glob.glob(os.path.join(source, '**', ext), recursive=True))
        return files

    def _get_last_modified(self, file_path: str) -> str:
        try:
            mtime = os.path.getmtime(file_path)
            return datetime.fromtimestamp(mtime).isoformat()
        except Exception:
            return ""

    def _load_pdf(self, file_path: str) -> List[Dict[str, Any]]:
        from pypdf import PdfReader
        reader = PdfReader(file_path)
        documents = []
        total_pages = len(reader.pages)
        title = ""
        author = ""
        creation_date = ""
        mtime_str = self._get_last_modified(file_path)
        if reader.metadata:
            title = reader.metadata.title or ""
            author = reader.metadata.author or ""
            creation_date = str(reader.metadata.get("/CreationDate", ""))
        
        for i, page in enumerate(reader.pages):
            text = page.extract_text() or ""
            if text.strip():
                c_hash = compute_content_hash(text)
                documents.append({
                    "text": text,
                    "source": file_path,
                    "metadata": {
                        "page": i + 1,
                        "page_number": i + 1,
                        "title": title,
                        "author": author,
                        "creation_date": creation_date,
                        "total_pages": total_pages,
                        "content_hash": c_hash,
                        "document_type": "pdf",
                        "last_modified": mtime_str
                    }
                })
        return documents

    def _load_docx(self, file_path: str) -> List[Dict[str, Any]]:
        import docx
        doc = docx.Document(file_path)
        documents = []
        current_section = ""
        mtime_str = self._get_last_modified(file_path)
        author = doc.core_properties.author if doc.core_properties and doc.core_properties.author else ""
        created = str(doc.core_properties.created) if doc.core_properties and doc.core_properties.created else ""
        
        for p_idx, para in enumerate(doc.paragraphs):
            if para.style and para.style.name.startswith("Heading"):
                current_section = para.text.strip()
            if para.text.strip():
                c_hash = compute_content_hash(para.text)
                documents.append({
                    "text": para.text,
                    "source": file_path,
                    "metadata": {
                        "section": current_section,
                        "source_section": current_section,
                        "paragraph_index": p_idx,
                        "style": para.style.name if para.style else "",
                        "author": author,
                        "created": created,
                        "content_hash": c_hash,
                        "document_type": "docx",
                        "last_modified": mtime_str
                    }
                })
        return documents

    def _load_json(self, file_path: str) -> List[Dict[str, Any]]:
        with open(file_path, 'r', encoding='utf-8', errors='replace') as f:
            data = json.load(f)
        documents = []
        mtime_str = self._get_last_modified(file_path)
        
        if isinstance(data, list):
            for idx, item in enumerate(data):
                flat_item = flatten_json(item) if isinstance(item, (dict, list)) else {"value": item}
                lines = [f"{k}: {v}" for k, v in flat_item.items()]
                text = "\n".join(lines)
                c_hash = compute_content_hash(text)
                meta = {
                    "item_index": idx,
                    "content_hash": c_hash,
                    "document_type": "json",
                    "last_modified": mtime_str
                }
                if isinstance(item, dict):
                    meta.update({k: str(v) for k, v in item.items() if not isinstance(v, (dict, list))})
                documents.append({"text": text, "source": file_path, "metadata": meta})
        elif isinstance(data, dict):
            flat_dict = flatten_json(data)
            lines = [f"{k}: {v}" for k, v in flat_dict.items()]
            text = "\n".join(lines)
            c_hash = compute_content_hash(text)
            documents.append({
                "text": text,
                "source": file_path,
                "metadata": {"content_hash": c_hash, "document_type": "json", "last_modified": mtime_str}
            })
        else:
            text = str(data)
            c_hash = compute_content_hash(text)
            documents.append({
                "text": text,
                "source": file_path,
                "metadata": {"content_hash": c_hash, "document_type": "json", "last_modified": mtime_str}
            })
        return documents

    def _load_html(self, file_path: str) -> List[Dict[str, Any]]:
        from bs4 import BeautifulSoup
        with open(file_path, 'r', encoding='utf-8', errors='replace') as f:
            html_content = f.read()
        soup = BeautifulSoup(html_content, 'html.parser')
        mtime_str = self._get_last_modified(file_path)
        
        # Remove non-content sections
        for element in soup(["script", "style", "nav", "footer", "header", "aside", "form"]):
            element.decompose()
            
        title = soup.title.string.strip() if soup.title and soup.title.string else ""
        
        # Process structured elements (headings, paragraphs, lists, tables, code)
        text_parts = []
        for elem in soup.find_all(['h1', 'h2', 'h3', 'h4', 'h5', 'h6', 'p', 'ul', 'ol', 'table', 'pre', 'code']):
            if elem.name.startswith('h'):
                text_parts.append(f"\n### {elem.get_text().strip()}")
            elif elem.name in ['ul', 'ol']:
                for li in elem.find_all('li'):
                    text_parts.append(f"- {li.get_text().strip()}")
            elif elem.name == 'table':
                rows = []
                for tr in elem.find_all('tr'):
                    cells = [td.get_text().strip() for td in tr.find_all(['td', 'th'])]
                    if cells:
                        rows.append(" | ".join(cells))
                if rows:
                    text_parts.append("\n" + "\n".join(rows))
            elif elem.name in ['pre', 'code']:
                text_parts.append(f"```\n{elem.get_text().strip()}\n```")
            else:
                p_text = elem.get_text().strip()
                if p_text:
                    text_parts.append(p_text)

        clean_text = "\n".join(text_parts).strip()
        if not clean_text:
            clean_text = soup.get_text(separator="\n").strip()

        c_hash = compute_content_hash(clean_text)
        return [{
            "text": clean_text,
            "source": file_path,
            "metadata": {
                "title": title,
                "type": "html",
                "document_type": "html",
                "content_hash": c_hash,
                "last_modified": mtime_str
            }
        }]

    def _load_pptx(self, file_path: str) -> List[Dict[str, Any]]:
        documents = []
        mtime_str = self._get_last_modified(file_path)
        try:
            import pptx
            prs = pptx.Presentation(file_path)
            for idx, slide in enumerate(prs.slides):
                slide_title = ""
                slide_lines = []
                for shape in slide.shapes:
                    if hasattr(shape, "text") and shape.text.strip():
                        if shape == slide.shapes.title or (hasattr(shape, "is_placeholder") and shape.is_placeholder):
                            slide_title = shape.text.strip()
                        if hasattr(shape, "text_frame"):
                            for paragraph in shape.text_frame.paragraphs:
                                text_str = paragraph.text.strip()
                                if text_str:
                                    indent = "  " * paragraph.level
                                    bullet = "- " if paragraph.level > 0 else ""
                                    slide_lines.append(f"{indent}{bullet}{text_str}")
                        else:
                            slide_lines.append(shape.text.strip())
                
                text = "\n".join(slide_lines).strip()
                if text:
                    c_hash = compute_content_hash(text)
                    documents.append({
                        "text": text,
                        "source": file_path,
                        "metadata": {
                            "slide": idx + 1,
                            "page_number": idx + 1,
                            "slide_title": slide_title,
                            "total_slides": len(prs.slides),
                            "content_hash": c_hash,
                            "document_type": "pptx",
                            "last_modified": mtime_str
                        }
                    })
        except ImportError:
            import zipfile
            import xml.etree.ElementTree as ET
            with zipfile.ZipFile(file_path, 'r') as zf:
                slide_files = sorted([f for f in zf.namelist() if f.startswith('ppt/slides/slide') and f.endswith('.xml')])
                for idx, slide_file in enumerate(slide_files):
                    xml_content = zf.read(slide_file)
                    tree = ET.fromstring(xml_content)
                    texts = [node.text for node in tree.iter() if node.tag.endswith('}t') and node.text]
                    text = "\n".join([f"- {t.strip()}" for t in texts if t.strip()])
                    if text:
                        c_hash = compute_content_hash(text)
                        documents.append({
                            "text": text,
                            "source": file_path,
                            "metadata": {
                                "slide": idx + 1,
                                "page_number": idx + 1,
                                "total_slides": len(slide_files),
                                "content_hash": c_hash,
                                "document_type": "pptx",
                                "last_modified": mtime_str
                            }
                        })
        return documents

    def _load_image(self, file_path: str) -> List[Dict[str, Any]]:
        """Loads and processes image files (OCR text, thumbnail, caption) for RAG indexing."""
        if __package__ and __package__.startswith("rag_project."):
            from ..image.image_processor import ImageProcessor
            from ..image.ocr_engine import OCREngine
            from ..image.captioner import ImageCaptioner
        else:
            from image.image_processor import ImageProcessor
            from image.ocr_engine import OCREngine
            from image.captioner import ImageCaptioner

        with open(file_path, 'rb') as f:
            image_bytes = f.read()

        filename = os.path.basename(file_path)
        mtime_str = self._get_last_modified(file_path)

        processor = ImageProcessor()
        p_info = processor.process_image(image_bytes, filename)

        ocr_engine = OCREngine()
        ocr_text = ocr_engine.extract_text(p_info["processed_bytes"])

        captioner = ImageCaptioner()
        caption = captioner.generate_caption(p_info["processed_bytes"])

        text_parts = []
        if caption:
            text_parts.append(f"[Image Description]: {caption}")
        if ocr_text:
            text_parts.append(f"[Extracted Text]:\n{ocr_text}")

        text = "\n\n".join(text_parts) if text_parts else f"Image file {filename}"
        c_hash = compute_content_hash(text)

        return [{
            "text": text,
            "source": file_path,
            "metadata": {
                "content_hash": c_hash,
                "document_type": "image",
                "last_modified": mtime_str,
                "thumbnail_b64": p_info["thumbnail_b64"],
                "width": p_info["width"],
                "height": p_info["height"],
                "page_number": 1,
                "caption": caption,
                "ocr_text": ocr_text
            }
        }]

    def load(self, file_path: str) -> List[Dict[str, Any]]:
        """Loads a file and returns a list of document objects with content hash deduplication."""
        if not os.path.exists(file_path):
            print(f"File not found: {file_path}")
            return []

        file_size = os.path.getsize(file_path)
        if file_size == 0:
            print(f"Loader: File {file_path} is empty (0 bytes). Skipping.")
            return []

        if file_size > MAX_FILE_SIZE_BYTES:
            print(f"Error: File {file_path} exceeds maximum allowed size of 50MB ({file_size} bytes)")
            return []

        ext = os.path.splitext(file_path)[1].lower()
        
        if not validate_file_magic_bytes(file_path, ext):
            print(f"Error: File {file_path} failed magic bytes validation for extension {ext}")
            return []

        mtime_str = self._get_last_modified(file_path)
        doc_type = ext.replace('.', '')

        documents = []
        try:
            if ext == '.csv':
                import pandas as pd
                df = pd.read_csv(file_path)
                for idx, row in df.iterrows():
                    text = " ".join(str(val) for val in row.values if pd.notna(val))
                    c_hash = compute_content_hash(text)
                    documents.append({
                        "text": text,
                        "source": file_path,
                        "metadata": {
                            "row": idx,
                            "content_hash": c_hash,
                            "document_type": "csv",
                            "last_modified": mtime_str,
                            **row.to_dict()
                        }
                    })
            elif ext == '.xlsx':
                import pandas as pd
                dfs = pd.read_excel(file_path, sheet_name=None)
                for sheet_name, df in dfs.items():
                    for idx, row in df.iterrows():
                        text = " ".join(str(val) for val in row.values if pd.notna(val))
                        c_hash = compute_content_hash(text)
                        documents.append({
                            "text": text,
                            "source": file_path,
                            "metadata": {
                                "sheet": sheet_name,
                                "row": idx,
                                "content_hash": c_hash,
                                "document_type": "xlsx",
                                "last_modified": mtime_str,
                                **row.to_dict()
                            }
                        })
            elif ext in ['.txt', '.md']:
                with open(file_path, 'r', encoding='utf-8', errors='replace') as f:
                    text = f.read()
                    c_hash = compute_content_hash(text)
                    documents.append({
                        "text": text,
                        "source": file_path,
                        "metadata": {
                            "content_hash": c_hash,
                            "document_type": doc_type,
                            "last_modified": mtime_str
                        }
                    })
            elif ext == '.pdf':
                documents = self._load_pdf(file_path)
            elif ext == '.docx':
                documents = self._load_docx(file_path)
            elif ext == '.json':
                documents = self._load_json(file_path)
            elif ext in ['.html', '.htm']:
                documents = self._load_html(file_path)
            elif ext == '.pptx':
                documents = self._load_pptx(file_path)
            elif ext in ['.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp']:
                documents = self._load_image(file_path)
            else:
                with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                    text = f.read()
                    c_hash = compute_content_hash(text)
                    documents.append({
                        "text": text,
                        "source": file_path,
                        "metadata": {
                            "content_hash": c_hash,
                            "document_type": doc_type,
                            "last_modified": mtime_str
                        }
                    })
        except Exception as e:
            print(f"Error loading {file_path}: {e}")

        # Document Deduplication by Content Hash
        unique_documents = []
        for doc in documents:
            chash = doc.get("metadata", {}).get("content_hash")
            if chash and chash in self.seen_content_hashes:
                print(f"Deduplication: Skipping duplicate chunk/content with hash {chash[:8]}...")
                continue
            if chash:
                self.seen_content_hashes.add(chash)
            unique_documents.append(doc)
            
        return unique_documents
