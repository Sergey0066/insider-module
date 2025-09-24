# -процесс обработки изображений
import easyocr
import cv2
import numpy as np
from natasha import (
    Segmenter,
    MorphVocab,
    NewsEmbedding,
    NewsMorphTagger,
    NewsSyntaxParser,
    NewsNERTagger,
    Doc
)
from loguru import logger
from PIL import Image
import pytesseract
import re
import os
from difflib import get_close_matches
from config import TEMP_DIR, OUTPUT_ANNOTATED_DIR, TEXT_DETECT_CONFIDENCE, MERGE_IOU_THRESHOLD
import hashlib 
# import hunspell  # Временно отключено
from typing import List, Tuple, Dict, Any, Optional


def _rect_iou(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ax2, ay2 = ax + aw, ay + ah
    bx2, by2 = bx + bw, by + bh
    inter_x1 = max(ax, bx)
    inter_y1 = max(ay, by)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    inter_w = max(0, inter_x2 - inter_x1)
    inter_h = max(0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h
    if inter_area == 0:
        return 0.0
    area_a = aw * ah
    area_b = bw * bh
    union = area_a + area_b - inter_area
    if union == 0:
        return 0.0
    return inter_area / union

class ImageProcessor:
    
    def __init__(self, lightweight: bool = False):
        with open('ru.txt', 'r', encoding='utf-8') as f:
            self.custom_vocab = [line.strip().lower() for line in f]

        self.temp_dir = TEMP_DIR
        self.allowlist = 'АБВГДЕЁЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯабвгдеёжзийклмнопрстуфхцчшщъыьэюяABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_,.?!:;/()@_&%+–—"\''
        self.textCorrector = self.TextCorrector('./pn/ru_RU.dic', './pn/ru_RU.aff', './pn/en_US.dic', './pn/en_US.aff')

        if not lightweight:
            self.reader = easyocr.Reader(
                lang_list=['ru', 'en'],
                detector=True,
                detect_network='dbnet18',
                model_storage_directory="model",
                download_enabled=True,
                quantize=False,  
            )
            self.segmenter = Segmenter()
            self.morph_vocab = MorphVocab()
            self.emb = NewsEmbedding()
            self.morph_tagger = NewsMorphTagger(self.emb)
            self.syntax_parser = NewsSyntaxParser(self.emb)
            self.ner_tagger = NewsNERTagger(self.emb)
        else:
            # Minimal placeholders for unit tests not using OCR/NLP
            self.reader = None
            self.segmenter = None
            self.morph_vocab = None
            self.emb = None
            self.morph_tagger = None
            self.syntax_parser = None
            self.ner_tagger = None

    def preprocess_image(self, image_path: str) -> Optional[np.ndarray]:
        try:
            img = cv2.imread(image_path)
            if img is None:
                raise ValueError(f"Не удалось прочитать изображение: {image_path}")
            img = cv2.fastNlMeansDenoisingColored(img, None, 10, 7, 21)

            img = cv2.resize(img, (0, 0), fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)

            lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
            l, a, b = cv2.split(lab)
            clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
            cl = clahe.apply(l)
            lab = cv2.merge((cl, a, b))
            enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

            gray = cv2.cvtColor(enhanced, cv2.COLOR_BGR2GRAY)
            gray = cv2.medianBlur(gray, 3)

            thresh = cv2.adaptiveThreshold(
                gray, 255,
                cv2.ADAPTIVE_THRESH_MEAN_C,
                cv2.THRESH_BINARY,
                27, 15
            )

            _, thresh = cv2.threshold(thresh, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

            denoised = cv2.fastNlMeansDenoising(thresh)
            return denoised

        except Exception as e:
            logger.error(f"Ошибка предобработке: {e}")
            return None

    def extract_text_tesseract(self, image_path: str) -> str:
        img = Image.open(image_path)
        text = pytesseract.image_to_string(img, lang="rus+eng", config='--psm 6 --oem 1')
        return text
    
    def extract_text(self, image_path: str) -> str:
        try:
            processed_img = self.preprocess_image(image_path)
            if processed_img is None:
                return ""

            results = self.reader.readtext(
                processed_img,
                allowlist=self.allowlist,
                detail=0,
                paragraph=True
            )

            text = " ".join(results)
            return text
        except Exception as e:
            logger.error(f"Ошибка OCR: {e}")
            return ""

    def process_text(self, text: str) -> str:
        try:
            doc = Doc(text)
            doc.segment(self.segmenter)
            doc.tag_morph(self.morph_tagger)
            doc.parse_syntax(self.syntax_parser)
            doc.tag_ner(self.ner_tagger)

            for span in doc.spans:
                span.normalize(self.morph_vocab)

            return " ".join([
                token.text for token in doc.tokens
                if not token.pos in {'PUNCT', 'SYMB'}
            ])
        except Exception as e:
            logger.error(f"Ошибка при обработке текста: {e}")
            return text

    def analyze_text(self, text: str) -> Dict[str, Any]:
        """Run Natasha analysis and extract entities and sentence structure."""
        result: Dict[str, Any] = {
            "persons": [],
            "orgs": [],
            "locations": [],
            "dates": [],
            "sentences": [],
            "tokens": [],
        }
        try:
            if not text:
                return result
            doc = Doc(text)
            doc.segment(self.segmenter)
            doc.tag_morph(self.morph_tagger)
            doc.parse_syntax(self.syntax_parser)
            doc.tag_ner(self.ner_tagger)

            for span in doc.spans:
                span.normalize(self.morph_vocab)

            for sent in doc.sents:
                result["sentences"].append(sent.text)
            for token in doc.tokens:
                result["tokens"].append({
                    "text": token.text,
                    "pos": token.pos,
                    "rel": token.rel,
                    "head_id": token.head_id,
                })
            for span in doc.spans:
                if span.type == 'PER':
                    result["persons"].append(span.normal)
                elif span.type == 'ORG':
                    result["orgs"].append(span.normal)
                elif span.type == 'LOC':
                    result["locations"].append(span.normal)
                elif span.type == 'DATE':
                    result["dates"].append(span.normal)
        except Exception as e:
            logger.error(f"Ошибка анализа текста: {e}")
        return result

    def clean_ocr_text(self, text: str) -> str:
        text = re.sub(r'(\w)-\s*(\w)', r'\1\2', text)
        text = re.sub(r'[^\w\s.,!?;:@/()\-–—]', '', text)
        mistakes = {
            r'\bсгг\b': 'сеть',
            r'\b[З3]адание\b': 'задание',
            r'\bв0\b': 'во'
        }

        text = re.sub(r'\.\s*\.\s*\.', '...', text) 
        text = re.sub(r'[•·∙·•]', '', text)
        text = re.sub(r'\s*\.\s*', ' ', text)
        text = re.sub(r'\s+', ' ', text)

        for pattern, fix in mistakes.items():
            text = re.sub(pattern, fix, text, flags=re.IGNORECASE)
        return text.strip()

    def calculate_image_hash(self, image_path: str) -> str:
        """Вычисляет хеш изображения для определения дубликатов"""
        try:
            img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
            if img is None:
                raise ValueError(f"Не удалось прочитать изображение: {image_path}")
                
            img = cv2.resize(img, (8, 8))
            avg = img.mean()
            hash_bits = img > avg
            hash_str = ''.join(['1' if bit else '0' for bit in hash_bits.flatten()])
            hash_hex = hex(int(hash_str, 2))[2:].zfill(16)
            
            return hash_hex
            
        except Exception as e:
            logger.error(f"Ошибка при вычислении хеша изображения {image_path}: {e}")
            return None
            
    def is_duplicate(self, image_path: str, image_hash: str) -> bool:
        """Проверяет, является ли изображение дубликатом"""
        try:
            current_hash = self.calculate_image_hash(image_path)
            if not current_hash:
                return False
            return current_hash == image_hash
            
        except Exception as e:
            logger.error(f"Ошибка при проверке дубликата {image_path}: {e}")
            return False

    def detect_text_regions(self, image: np.ndarray, confidence_threshold: float = None) -> List[Tuple[int, int, int, int]]:
        """Detect text regions using EasyOCR detector and return list of axis-aligned rectangles (x, y, w, h)."""
        regions: List[Tuple[int, int, int, int]] = []
        try:
            if confidence_threshold is None:
                confidence_threshold = TEXT_DETECT_CONFIDENCE
            detections = self.reader.readtext(image, detail=1, paragraph=False)
            for det in detections:
                if len(det) < 3:
                    # Unexpected format
                    continue
                box_pts, text, conf = det
                try:
                    if conf is not None and conf < confidence_threshold:
                        continue
                except Exception:
                    # Some models may return conf as None or missing
                    pass
                xs = [int(pt[0]) for pt in box_pts]
                ys = [int(pt[1]) for pt in box_pts]
                x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)
                w = max(1, x2 - x1)
                h = max(1, y2 - y1)
                regions.append((x1, y1, w, h))
        except Exception as e:
            logger.error(f"Ошибка детекции текстовых областей: {e}")
        return regions

    def merge_overlapping_regions(self, regions: List[Tuple[int, int, int, int]], iou_threshold: float = None) -> List[Tuple[int, int, int, int]]:
        """Merge overlapping rectangles by IoU threshold."""
        if iou_threshold is None:
            iou_threshold = MERGE_IOU_THRESHOLD
        if not regions:
            return []
        regions_sorted = sorted(regions, key=lambda r: (r[1], r[0]))
        merged: List[Tuple[int, int, int, int]] = []
        for rect in regions_sorted:
            has_merged = False
            for idx in range(len(merged)):
                iou = _rect_iou(merged[idx], rect)
                if iou >= iou_threshold:
                    # Merge by union box
                    ax, ay, aw, ah = merged[idx]
                    bx, by, bw, bh = rect
                    x1 = min(ax, bx)
                    y1 = min(ay, by)
                    x2 = max(ax + aw, bx + bw)
                    y2 = max(ay + ah, by + bh)
                    merged[idx] = (x1, y1, max(1, x2 - x1), max(1, y2 - y1))
                    has_merged = True
                    break
            if not has_merged:
                merged.append(rect)
        return merged

    def _hash_crop(self, crop: np.ndarray) -> str:
        try:
            ok, buf = cv2.imencode('.png', crop)
            if not ok:
                # Fallback to simple hash of bytes
                return hashlib.sha1(crop.tobytes()).hexdigest()
            return hashlib.sha1(bytes(buf)).hexdigest()
        except Exception:
            return hashlib.sha1(crop.tobytes()).hexdigest()

    def ocr_blocks(self, image: np.ndarray, regions: List[Tuple[int, int, int, int]]) -> List[Dict[str, Any]]:
        """Run OCR on each region and return list of blocks with text and metadata."""
        blocks: List[Dict[str, Any]] = []
        if image is None or len(regions) == 0:
            return blocks
        h_img, w_img = image.shape[:2]
        for (x, y, w, h) in regions:
            x0 = max(0, x - 2)
            y0 = max(0, y - 2)
            x1 = min(w_img, x + w + 2)
            y1 = min(h_img, y + h + 2)
            crop = image[y0:y1, x0:x1]
            text_lines = self.reader.readtext(crop, allowlist=self.allowlist, detail=0, paragraph=True)
            text = " ".join(text_lines).strip()
            text = self.clean_ocr_text(text)
            corrected = self.textCorrector.correct_vocub(text)
            block_hash = self._hash_crop(crop)
            blocks.append({
                "bbox": [int(x), int(y), int(w), int(h)],
                "text": corrected,
                "hash": block_hash,
            })
        return blocks

    def annotate_and_save(self, image: np.ndarray, regions: List[Tuple[int, int, int, int]], out_path: str) -> Optional[str]:
        try:
            annotated = image.copy()
            for idx, (x, y, w, h) in enumerate(regions, start=1):
                cv2.rectangle(annotated, (x, y), (x + w, y + h), (0, 255, 0), 2)
                cv2.putText(annotated, str(idx), (x, max(0, y - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            os.makedirs(os.path.dirname(out_path), exist_ok=True)
            cv2.imwrite(out_path, annotated)
            return out_path
        except Exception as e:
            logger.warning(f"Не удалось сохранить аннотированное изображение: {e}")
            return None

    def process_image(self, image_path: str) -> str:
        """Обрабатывает изображение и возвращает распознанный текст (цельная строка)."""
        try:
            if not os.path.exists(image_path):
                raise FileNotFoundError(f"Файл не найден: {image_path}")
            file_size = os.path.getsize(image_path)
            image_hash = self.calculate_image_hash(image_path)
            if not image_hash:
                raise ValueError("Не удалось вычислить хеш изображения")

            # Prefer block-wise OCR for higher quality
            img_color = cv2.imread(image_path)
            if img_color is None:
                raise ValueError(f"Не удалось прочитать изображение: {image_path}")
            # Detect and merge regions
            regions = self.detect_text_regions(img_color)
            regions = self.merge_overlapping_regions(regions)
            blocks = self.ocr_blocks(img_color, regions)
            joined = " ".join([b["text"] for b in blocks]).strip()
            if not joined:
                # fallback to whole-image OCRs
                raw_text = self.extract_text(image_path)
                raw_text_tesseract = self.extract_text_tesseract(image_path)
                raw_text = self.clean_ocr_text(raw_text)
                raw_text_tesseract = self.clean_ocr_text(raw_text_tesseract)
                corrected_text = self.textCorrector.correct_vocub(raw_text)
                corrected_text_tesseract = self.textCorrector.correct_vocub(raw_text_tesseract)
                processed_text = self.process_text(corrected_text)
                processed_text_tesseract = self.process_text(corrected_text_tesseract)
                return processed_text or processed_text_tesseract
            processed_text = self.process_text(joined)
            return processed_text
        except Exception as e:
            logger.error(f"Ошибка при обработке изображения {image_path}: {e}")
            return None

    def process_image_blocks(self, image_path: str) -> Dict[str, Any]:
        """Full block-wise pipeline with regions, OCR, corrections, NLP and annotation.

        Returns:
            dict with keys: image_hash, file_size, blocks, text_joined, nlp, annotated_path
        """
        result: Dict[str, Any] = {
            "image_hash": None,
            "file_size": None,
            "blocks": [],
            "text_joined": "",
            "nlp": {},
            "annotated_path": None,
        }
        try:
            if not os.path.exists(image_path):
                raise FileNotFoundError(f"Файл не найден: {image_path}")
            result["file_size"] = os.path.getsize(image_path)
            result["image_hash"] = self.calculate_image_hash(image_path)
            img_color = cv2.imread(image_path)
            if img_color is None:
                raise ValueError(f"Не удалось прочитать изображение: {image_path}")
            regions = self.detect_text_regions(img_color)
            regions = self.merge_overlapping_regions(regions)
            blocks = self.ocr_blocks(img_color, regions)
            # Deduplicate blocks by hash
            seen_hashes = set()
            unique_blocks: List[Dict[str, Any]] = []
            for b in blocks:
                if b["hash"] in seen_hashes:
                    continue
                seen_hashes.add(b["hash"])
                unique_blocks.append(b)
            result["blocks"] = unique_blocks
            joined = " ".join([b["text"] for b in unique_blocks]).strip()
            if not joined:
                # fallback to whole image
                raw_text = self.extract_text(image_path)
                raw_text = self.clean_ocr_text(raw_text)
                joined = self.textCorrector.correct_vocub(raw_text)
            result["text_joined"] = joined
            result["nlp"] = self.analyze_text(joined)
            # Save annotated image
            base = os.path.basename(image_path)
            annotated_path = os.path.join(str(OUTPUT_ANNOTATED_DIR), f"annotated_{base}")
            result["annotated_path"] = self.annotate_and_save(img_color, regions, annotated_path)
        except Exception as e:
            logger.error(f"Ошибка блоковой обработки изображения {image_path}: {e}")
        return result

    def cleanup(self):
        """Очищает временные файлы"""
        try:
            for file in os.listdir(self.temp_dir):
                file_path = os.path.join(self.temp_dir, file)
                try:
                    if os.path.isfile(file_path):
                        os.remove(file_path)
                except Exception as e:
                    logger.warning(f"Не удалось удалить временный файл {file_path}: {e}")
        except Exception as e:
            logger.error(f"Ошибка при очистке временных файлов: {e}") 
    
    # внутренний класс
    class TextCorrector: 
        def __init__(self, dic_path_ru, aff_path_ru, dic_path_en, aff_path_en):
            # Временно отключено hunspell
            pass

        def correct_vocub(self, text: str) -> str:
            # Временно возвращаем текст без исправления
            return text

        def is_russian(self, word: str) -> bool:
            return any('а' <= char <= 'я' or 'А' <= char <= 'Я' for char in word)

