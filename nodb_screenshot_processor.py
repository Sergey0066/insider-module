import json
import os
import signal
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Set

from loguru import logger

from config import (
    TEMP_DIR,
    OUTPUT_RESULTS_DIR,
    MAX_WORKERS,
    SCHEDULE_INTERVAL,
    INSIDER_USER_IDS,
)
from image_processor import ImageProcessor
from nodb_insider_service import InsiderClient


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


class NoDBScreenshotProcessor:
    """Pipeline without a database: fetch → download → detect/OCR → correct → NLP → JSON output."""

    def __init__(self) -> None:
        self.running = True
        self.client = InsiderClient()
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
            # Not all platforms support these
            pass

    def _handle_shutdown(self, signum, frame) -> None:  # type: ignore[no-untyped-def]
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
            "user_id": meta.get("user_id"),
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

    def _process_single_screenshot(self, screenshot_data: Dict[str, Any]) -> Optional[str]:
        try:
            file_id = str(screenshot_data["data"]["file"])  # screenshot id
            user_id = str(screenshot_data.get("userId") or screenshot_data.get("user_id") or "")
        except Exception:
            logger.error("Неверная структура данных скриншота")
            return None

        if file_id in self.processed_file_ids:
            logger.debug(f"Скриншот {file_id} уже обработан — пропуск")
            return None

        temp_path = os.path.join(str(TEMP_DIR), f"{file_id}.jpg")
        if not self.client.download_screenshot(file_id, temp_path):
            logger.warning(f"Не удалось скачать скриншот {file_id}")
            return None

        # Compute hash and deduplicate
        img_hash = self.image_processor.calculate_image_hash(temp_path)
        if not img_hash:
            logger.warning(f"Не удалось вычислить хеш для {file_id}")
            try:
                os.remove(temp_path)
            except OSError:
                pass
            return None
        if img_hash in self.processed_hashes:
            logger.debug(f"Скриншот {file_id} является дубликатом по хешу — пропуск")
            try:
                os.remove(temp_path)
            except OSError:
                pass
            self.processed_file_ids.add(file_id)
            self._update_registry()
            return None

        # Process blocks
        result = self.image_processor.process_image_blocks(temp_path)
        # Fuse block cache (only write; next runs can leverage stored texts)
        for block in result.get("blocks", []):
            bh = block.get("hash")
            bt = block.get("text", "")
            if bh and bt and bh not in self.block_cache:
                self.block_cache[bh] = bt

        meta = {"user_id": user_id}
        out_json = self._save_result_json(file_id, result, meta)

        # Update registry and cleanup
        self.processed_file_ids.add(file_id)
        self.processed_hashes.add(img_hash)
        self._update_registry()
        self._update_block_cache()
        try:
            os.remove(temp_path)
        except OSError:
            pass

        logger.info(f"Обработан скриншот {file_id} → {out_json}")
        return out_json

    def process_user(self, user_id: str) -> None:
        logger.info(f"Обработка скриншотов пользователя {user_id}")
        screenshots = self.client.get_screenshots(
            user_id,
            start_date=datetime.now() - timedelta(days=1),
            end_date=datetime.now(),
        )
        if not screenshots:
            logger.info("Скриншоты не найдены")
            return
        futures = []
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
            for s in screenshots:
                if not self.running:
                    break
                futures.append(executor.submit(self._process_single_screenshot, s))
            for fut in as_completed(futures):
                try:
                    fut.result()
                except Exception as e:
                    logger.error(f"Ошибка потока обработки: {e}")

    def process_all(self) -> None:
        # Resolve user list
        if INSIDER_USER_IDS:
            user_ids = INSIDER_USER_IDS
        else:
            emps = self.client.get_employees()
            user_ids = [str(e.get("id")) for e in emps if e and e.get("id") is not None]
        logger.info(f"Найдено {len(user_ids)} пользователей для обработки")
        for uid in user_ids:
            if not self.running:
                break
            self.process_user(uid)
        # Cleanup temp directory
        self.image_processor.cleanup()

    def run_once(self) -> None:
        self.process_all()

    def run_scheduled(self) -> None:
        logger.info("Запуск планировщика без БД")
        while self.running:
            start = time.time()
            self.run_once()
            elapsed = time.time() - start
            to_sleep = max(0, SCHEDULE_INTERVAL - elapsed)
            if to_sleep > 0:
                logger.info(f"Ожидание {to_sleep:.1f} секунд до следующего запуска")
                time.sleep(to_sleep)



