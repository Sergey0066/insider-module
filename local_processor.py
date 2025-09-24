import json
import os
import signal
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Set
from PIL import Image, ImageDraw, ImageFont
import shutil

from loguru import logger

from config import (
    TEMP_DIR,
    OUTPUT_RESULTS_DIR,
    MAX_WORKERS,
    SCHEDULE_INTERVAL,
)
from image_processor import ImageProcessor


REGISTRY_FILE = os.path.join(str(OUTPUT_RESULTS_DIR), "processed_registry.json")
BLOCK_CACHE_FILE = os.path.join(str(OUTPUT_RESULTS_DIR), "block_cache.json")
INDEX_JSONL = os.path.join(str(OUTPUT_RESULTS_DIR), "index.jsonl")


def _load_json_file(path: str, default: Any) -> Any:
    try:
        if not os.path.exists(path):
            return default
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return default


def _save_json_file(path: str, data: Any) -> None:
    tmp = f"{path}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


class LocalImageCreator:
    """Создает тестовые изображения с текстом."""
    
    def __init__(self):
        self.test_images_dir = "temp/test_images"
        os.makedirs(self.test_images_dir, exist_ok=True)
        self._create_test_images()
    
    def _create_test_images(self):
        """Создает тестовые изображения с различными текстами."""
        test_cases = [
            {
                "filename": "test_1_russian.jpg",
                "text": "Привет! Это тестовый скриншот с русским текстом.\nСистема автоматического анализа изображений работает корректно.",
                "bg_color": (255, 255, 255)
            },
            {
                "filename": "test_2_english.jpg", 
                "text": "Hello World! This is English text for testing.\nOCR system is working properly with multilingual support.",
                "bg_color": (240, 248, 255)
            },
            {
                "filename": "test_3_document.jpg",
                "text": "Документ: Отчет за сентябрь 2024\nСотрудник: Иванов Иван Иванович\nДата: 24.09.2024\nСтатус: Утвержден",
                "bg_color": (255, 250, 240)
            },
            {
                "filename": "test_4_meeting.jpg",
                "text": "Meeting at 15:30\nParticipants: John Smith, Mary Johnson, Петр Петров\nLocation: Conference Room A\nAgenda: Project discussion",
                "bg_color": (245, 255, 245)
            },
            {
                "filename": "test_5_task.jpg",
                "text": "Задача: Разработка модуля распознавания\nСтатус: В работе\nПриоритет: Высокий\nСрок: до 30.09.2024\nОтветственный: Сидоров А.А.",
                "bg_color": (255, 245, 245)
            },
            {
                "filename": "test_6_mixed.jpg",
                "text": "Mixed Language Test / Смешанный тест\nEmail: test@company.com\nPhone: +7 (495) 123-45-67\nWebsite: www.company.ru",
                "bg_color": (250, 250, 250)
            }
        ]
        
        for case in test_cases:
            self._create_image_with_text(case["filename"], case["text"], case["bg_color"])
    
    def _create_image_with_text(self, filename: str, text: str, bg_color: tuple):
        """Создает изображение с текстом."""
        try:
            # Создаем изображение
            img = Image.new('RGB', (1000, 700), color=bg_color)
            draw = ImageDraw.Draw(img)
            
            # Пытаемся использовать системный шрифт
            try:
                font = ImageFont.truetype("arial.ttf", 28)
            except:
                try:
                    font = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 28)
                except:
                    font = ImageFont.load_default()
            
            # Разбиваем текст на строки
            lines = text.split('\n')
            y_offset = 80
            
            for line in lines:
                draw.text((60, y_offset), line, fill='black', font=font)
                y_offset += 50
            
            # Добавляем рамку
            draw.rectangle([(20, 20), (980, 680)], outline='gray', width=2)
            
            # Сохраняем изображение
            img_path = os.path.join(self.test_images_dir, filename)
            img.save(img_path, 'JPEG', quality=95)
            logger.info(f"Создано тестовое изображение: {img_path}")
            
        except Exception as e:
            logger.error(f"Ошибка создания изображения {filename}: {e}")
    
    def get_test_images(self) -> List[str]:
        """Возвращает список созданных тестовых изображений."""
        if not os.path.exists(self.test_images_dir):
            return []
        
        image_files = [f for f in os.listdir(self.test_images_dir) 
                      if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        return [os.path.join(self.test_images_dir, f) for f in image_files]


class LocalScreenshotProcessor:
    """Локальный процессор для тестирования без внешнего API."""

    def __init__(self) -> None:
        self.running = True
        self.image_creator = LocalImageCreator()
        self.image_processor = ImageProcessor()
        os.makedirs(TEMP_DIR, exist_ok=True)
        self._install_signal_handlers()

        # Registry for deduplication
        reg = _load_json_file(REGISTRY_FILE, default={"file_ids": [], "image_hashes": []})
        self.processed_file_ids: Set[str] = set(reg.get("file_ids", []))
        self.processed_hashes: Set[str] = set(reg.get("image_hashes", []))
        self.block_cache: Dict[str, str] = _load_json_file(BLOCK_CACHE_FILE, default={})

    def _install_signal_handlers(self) -> None:
        try:
            signal.signal(signal.SIGINT, self._handle_shutdown)
            signal.signal(signal.SIGTERM, self._handle_shutdown)
        except Exception:
            pass

    def _handle_shutdown(self, signum, frame) -> None:
        logger.info("Получен сигнал завершения. Завершаем работу...")
        self.running = False

    def _update_registry(self) -> None:
        data = {
            "file_ids": sorted(list(self.processed_file_ids)),
            "image_hashes": sorted(list(self.processed_hashes)),
        }
        _save_json_file(REGISTRY_FILE, data)

    def _update_block_cache(self) -> None:
        _save_json_file(BLOCK_CACHE_FILE, self.block_cache)

    def _append_index(self, record: Dict[str, Any]) -> None:
        try:
            with open(INDEX_JSONL, "a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
        except Exception as e:
            logger.warning(f"Не удалось записать в индекс: {e}")

    def _save_result_json(self, file_id: str, result: Dict[str, Any], meta: Dict[str, Any]) -> str:
        out_path = os.path.join(str(OUTPUT_RESULTS_DIR), f"{file_id}.json")
        payload = {
            "file_id": file_id,
            "meta": meta,
            "result": result,
            "processed_at": datetime.utcnow().isoformat(timespec="seconds") + "Z",
        }
        _save_json_file(out_path, payload)
        
        # Also append to index
        index_record = {
            "file_id": file_id,
            "user_id": meta.get("user_id", "local_test"),
            "image_hash": result.get("image_hash"),
            "file_size": result.get("file_size"),
            "text_size": len(result.get("text_joined", "")),
            "persons": result.get("nlp", {}).get("persons", []),
            "dates": result.get("nlp", {}).get("dates", []),
            "annotated_path": result.get("annotated_path"),
            "processed_at": payload["processed_at"],
        }
        self._append_index(index_record)
        return out_path

    def _process_single_image(self, image_path: str) -> Optional[str]:
        """Обрабатывает одно изображение."""
        try:
            file_id = f"local_{os.path.basename(image_path)}"
            
            if file_id in self.processed_file_ids:
                logger.debug(f"Изображение {file_id} уже обработано — пропуск")
                return None

            # Копируем изображение во временную папку
            temp_path = os.path.join(str(TEMP_DIR), f"{file_id}")
            shutil.copy2(image_path, temp_path)

            # Вычисляем хеш и проверяем дубликаты
            img_hash = self.image_processor.calculate_image_hash(temp_path)
            if not img_hash:
                logger.warning(f"Не удалось вычислить хеш для {file_id}")
                try:
                    os.remove(temp_path)
                except OSError:
                    pass
                return None
                
            if img_hash in self.processed_hashes:
                logger.debug(f"Изображение {file_id} является дубликатом по хешу — пропуск")
                try:
                    os.remove(temp_path)
                except OSError:
                    pass
                self.processed_file_ids.add(file_id)
                self._update_registry()
                return None

            # Обрабатываем изображение
            result = self.image_processor.process_image_blocks(temp_path)
            
            # Обновляем кэш блоков
            for block in result.get("blocks", []):
                bh = block.get("hash")
                bt = block.get("text", "")
                if bh and bt and bh not in self.block_cache:
                    self.block_cache[bh] = bt

            meta = {"user_id": "local_test", "source": image_path}
            out_json = self._save_result_json(file_id, result, meta)

            # Обновляем реестр и очищаем
            self.processed_file_ids.add(file_id)
            self.processed_hashes.add(img_hash)
            self._update_registry()
            self._update_block_cache()
            
            try:
                os.remove(temp_path)
            except OSError:
                pass

            logger.info(f"Обработано изображение {file_id} → {out_json}")
            return out_json
            
        except Exception as e:
            logger.error(f"Ошибка обработки изображения {image_path}: {e}")
            return None

    def process_local_images(self) -> None:
        """Обрабатывает все локальные тестовые изображения."""
        logger.info("Начало обработки локальных тестовых изображений")
        
        test_images = self.image_creator.get_test_images()
        if not test_images:
            logger.warning("Не найдено тестовых изображений")
            return
            
        logger.info(f"Найдено {len(test_images)} тестовых изображений")
        
        futures = []
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
            for img_path in test_images:
                if not self.running:
                    break
                futures.append(executor.submit(self._process_single_image, img_path))
                
            for fut in as_completed(futures):
                try:
                    fut.result()
                except Exception as e:
                    logger.error(f"Ошибка потока обработки: {e}")

        # Очистка временных файлов
        self.image_processor.cleanup()
        logger.info("Завершена обработка локальных изображений")

    def run_once(self) -> None:
        """Запускает однократную обработку."""
        self.process_local_images()

    def run_scheduled(self) -> None:
        """Запускает периодическую обработку."""
        logger.info("Запуск локального планировщика")
        while self.running:
            start = time.time()
            self.run_once()
            elapsed = time.time() - start
            to_sleep = max(0, SCHEDULE_INTERVAL - elapsed)
            if to_sleep > 0:
                logger.info(f"Ожидание {to_sleep:.1f} секунд до следующего запуска")
                time.sleep(to_sleep)

