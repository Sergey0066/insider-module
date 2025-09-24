import sys
import os
from loguru import logger
from PIL import Image, ImageDraw, ImageFont
from image_processor import ImageProcessor

logger.add("screenshot_processor.log", rotation="1 day", retention="7 days", level="INFO")

def create_simple_test_image():
    """Создает простое тестовое изображение."""
    os.makedirs("temp", exist_ok=True)
    
    # Создаем изображение
    img = Image.new('RGB', (800, 400), color='white')
    draw = ImageDraw.Draw(img)
    
    # Пытаемся использовать системный шрифт
    try:
        font = ImageFont.truetype("arial.ttf", 32)
    except:
        try:
            font = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 32)
        except:
            font = ImageFont.load_default()
    
    # Текст для тестирования
    text = """Привет! Это тестовый скриншот.
Hello World! This is English text.
Дата: 24.09.2024
Сотрудник: Иванов И.И.
Email: test@company.com"""
    
    # Разбиваем текст на строки
    lines = text.split('\n')
    y_offset = 50
    
    for line in lines:
        draw.text((50, y_offset), line, fill='black', font=font)
        y_offset += 50
    
    # Сохраняем изображение
    img_path = "temp/simple_test.jpg"
    img.save(img_path, 'JPEG', quality=95)
    logger.info(f"Создано тестовое изображение: {img_path}")
    return img_path

def process_simple_image(image_path):
    """Обрабатывает изображение простым способом."""
    try:
        logger.info(f"Обработка изображения: {image_path}")
        
        # Создаем процессор
        processor = ImageProcessor()
        
        # Простая обработка без детекции областей
        result = processor.process_image(image_path)
        
        if result:
            logger.info(f"✅ Распознанный текст: {result}")
            
            # Анализ текста
            nlp_result = processor.analyze_text(result)
            logger.info(f"📊 Найденные сущности:")
            logger.info(f"   👥 Люди: {nlp_result.get('persons', [])}")
            logger.info(f"   🏢 Организации: {nlp_result.get('orgs', [])}")
            logger.info(f"   📍 Места: {nlp_result.get('locations', [])}")
            logger.info(f"   📅 Даты: {nlp_result.get('dates', [])}")
            
            return result, nlp_result
        else:
            logger.warning("❌ Не удалось распознать текст")
            return None, None
            
    except Exception as e:
        logger.error(f"❌ Ошибка обработки: {e}")
        return None, None

if __name__ == "__main__":
    try:
        logger.info("🚀 Простое локальное тестирование OCR")
        
        # Создаем тестовое изображение
        logger.info("📁 Создание тестового изображения...")
        image_path = create_simple_test_image()
        
        # Обрабатываем изображение
        logger.info("🔍 Обработка изображения...")
        text, nlp = process_simple_image(image_path)
        
        if text:
            logger.info("✅ Тестирование завершено успешно!")
            logger.info(f"📝 Распознанный текст: {text}")
        else:
            logger.warning("⚠️ Текст не распознан")
            
    except Exception as e:
        logger.critical(f"❌ Критическая ошибка: {e}")
        sys.exit(1)

