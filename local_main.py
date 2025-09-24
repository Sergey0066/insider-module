import sys
from loguru import logger
from local_processor import LocalScreenshotProcessor

logger.add("screenshot_processor.log", rotation="1 day", retention="7 days", level="INFO")

if __name__ == "__main__":
    try:
        logger.info("🚀 Запуск локального тестирования системы анализа изображений")
        logger.info("📁 Создание тестовых изображений с текстом...")
        
        processor = LocalScreenshotProcessor()
        
        logger.info("🔍 Начало обработки тестовых изображений...")
        processor.run_once()
        
        logger.info("✅ Локальное тестирование завершено успешно!")
        logger.info("📊 Результаты сохранены в папке 'output/'")
        logger.info("🖼️  Аннотированные изображения в 'output/annotated/'")
        logger.info("📄 JSON результаты в 'output/results/'")
        
    except Exception as e:
        logger.critical(f"❌ Критическая ошибка при локальном тестировании: {e}")
        sys.exit(1)

