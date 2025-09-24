import schedule
import time
import sys
from loguru import logger
from config import NO_DB_MODE, RUN_SCHEDULED

logger.add("screenshot_processor.log", rotation="1 day", retention="7 days", level="INFO")

if __name__ == "__main__":
    try:
        if NO_DB_MODE:
            from nodb_screenshot_processor import NoDBScreenshotProcessor

            processor = NoDBScreenshotProcessor()
            if RUN_SCHEDULED:
                processor.run_scheduled()
            else:
                processor.run_once()
        else:
            from db.database import init_db
            from screenshot_processor import ScreenshotProcessor

            init_db()
            processor = ScreenshotProcessor()
            processor.run()
    except Exception as e:
        logger.critical(f"Критическая ошибка при запуске программы: {e}")
        sys.exit(1)
