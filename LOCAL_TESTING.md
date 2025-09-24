# Локальное тестирование системы анализа изображений

## Быстрый запуск

### Вариант 1: Через bat-файл (Windows)
```cmd
run_local.bat
```

### Вариант 2: Через Python
```powershell
# Активация виртуального окружения
.venv\Scripts\activate

# Запуск локального тестирования
python local_main.py
```

## Что происходит

1. **Создание тестовых изображений** - система автоматически создает 6 тестовых изображений с различными текстами:
   - Русский текст
   - Английский текст  
   - Документ с датами и именами
   - Встреча с участниками
   - Задача с приоритетами
   - Смешанный текст

2. **Обработка изображений**:
   - Детекция текстовых областей (EasyOCR)
   - Объединение пересекающихся областей
   - OCR распознавание по блокам
   - Очистка и исправление текста
   - Морфологический анализ (Natasha)
   - Извлечение сущностей (имена, даты, организации)

3. **Сохранение результатов**:
   - `output/results/*.json` - детальные результаты по каждому изображению
   - `output/results/index.jsonl` - индекс всех обработок
   - `output/annotated/annotated_*.jpg` - изображения с выделенными текстовыми блоками

## Структура результатов

### JSON файл результата содержит:
```json
{
  "file_id": "local_test_1_russian.jpg",
  "meta": {
    "user_id": "local_test",
    "source": "temp/test_images/test_1_russian.jpg"
  },
  "result": {
    "image_hash": "abc123...",
    "file_size": 45678,
    "blocks": [
      {
        "bbox": [x, y, width, height],
        "text": "распознанный текст",
        "hash": "block_hash"
      }
    ],
    "text_joined": "весь текст изображения",
    "nlp": {
      "persons": ["Иванов И.И."],
      "orgs": ["Компания"],
      "locations": ["Москва"],
      "dates": ["24.09.2024"],
      "sentences": ["предложение 1", "предложение 2"],
      "tokens": [...]
    },
    "annotated_path": "output/annotated/annotated_test_1_russian.jpg"
  },
  "processed_at": "2024-09-24T05:51:47Z"
}
```

### Index.jsonl содержит краткую информацию:
```json
{"file_id": "local_test_1_russian.jpg", "user_id": "local_test", "image_hash": "abc123...", "file_size": 45678, "text_size": 150, "persons": ["Иванов"], "dates": ["24.09.2024"], "processed_at": "2024-09-24T05:51:47Z"}
```

## Добавление своих изображений

1. Поместите изображения в папку `temp/test_images/`
2. Запустите `python local_main.py`
3. Система автоматически обработает новые изображения

## Настройки

Переменные окружения в `.env`:
- `MAX_WORKERS=4` - количество потоков обработки
- `TEXT_DETECT_CONFIDENCE=0.5` - порог уверенности детекции текста
- `MERGE_IOU_THRESHOLD=0.2` - порог объединения пересекающихся областей

## Логи

Все логи сохраняются в `screenshot_processor.log` с ротацией каждый день.

## Устранение проблем

### Ошибка "No module named 'easyocr'"
```powershell
.venv\Scripts\python.exe -m pip install easyocr
```

### Ошибка "No module named 'natasha'"
```powershell
.venv\Scripts\python.exe -m pip install natasha
```

### Предупреждения о компиляторе
Это нормально - EasyOCR будет работать на CPU без GPU ускорения.

