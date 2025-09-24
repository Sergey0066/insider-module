import sys
from loguru import logger
from simple_local_processor import SimpleLocalScreenshotProcessor

logger.add("screenshot_processor.log", rotation="1 day", retention="7 days", level="INFO")

if __name__ == "__main__":
    try:
        logger.info("🚀 Запуск простого локального тестирования с Tesseract-подобным OCR")
        logger.info("📁 Создание тестовых изображений с текстом...")
        
        processor = SimpleLocalScreenshotProcessor()
        
        logger.info("🔍 Начало обработки тестовых изображений...")
        processor.run_once()
        
        logger.info("✅ Простое локальное тестирование завершено успешно!")
        logger.info("📊 Результаты сохранены в папке 'output/'")
        logger.info("🖼️  Аннотированные изображения в 'output/annotated/'")
        logger.info("📄 JSON результаты в 'output/results/'")
        
    except Exception as e:
        logger.critical(f"❌ Критическая ошибка при простом локальном тестировании: {e}")
        sys.exit(1)

