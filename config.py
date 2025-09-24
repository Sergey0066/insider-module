import os
from dotenv import load_dotenv
from pathlib import Path

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
TEMP_DIR = BASE_DIR / os.getenv('TEMP_DIR', 'temp')

TEMP_DIR.mkdir(exist_ok=True)

# No-DB mode and output directories
NO_DB_MODE = os.getenv('NO_DB_MODE', '1') == '1'
RUN_SCHEDULED = os.getenv('RUN_SCHEDULED', '0') == '1'
OUTPUT_DIR = BASE_DIR / os.getenv('OUTPUT_DIR', 'output')
OUTPUT_RESULTS_DIR = OUTPUT_DIR / 'results'
OUTPUT_ANNOTATED_DIR = OUTPUT_DIR / 'annotated'
OUTPUT_DIR.mkdir(exist_ok=True)
OUTPUT_RESULTS_DIR.mkdir(exist_ok=True)
OUTPUT_ANNOTATED_DIR.mkdir(exist_ok=True)

INSIDER_API_URL = os.getenv('INSIDER_API_URL')
INSIDER_API_KEY = os.getenv('INSIDER_API_KEY')

# Optional: restrict processing to specific user IDs (comma-separated)
INSIDER_USER_IDS = [u.strip() for u in os.getenv('INSIDER_USER_IDS', '').split(',') if u.strip()]

DATABASE_URL = os.getenv('DATABASE_URL', 'sqlite:///screenshots.db')

BATCH_SIZE = int(os.getenv('BATCH_SIZE', 20))
SCHEDULE_INTERVAL = int(os.getenv('SCHEDULE_INTERVAL', 60)) 

# Concurrency and detection settings
MAX_WORKERS = int(os.getenv('MAX_WORKERS', 4))
TEXT_DETECT_CONFIDENCE = float(os.getenv('TEXT_DETECT_CONFIDENCE', 0.5))
MERGE_IOU_THRESHOLD = float(os.getenv('MERGE_IOU_THRESHOLD', 0.2))

LOG_LEVEL = os.getenv('LOG_LEVEL', 'INFO')
LOG_FILE = BASE_DIR / 'app.log'

if not all([INSIDER_API_URL, INSIDER_API_KEY]):
    raise ValueError("Необходимо указать INSIDER_API_URL и INSIDER_API_KEY в .env файле")

UPLOAD_FOLDER = "static/uploads"
PROCESSED_FOLDER = "static/processed"
STATIC_FOLDER = "static"
FAVICON_PATH = "static/favicon.png"
FONT_PATH = "arial.ttf"

HOST = "0.0.0.0"
PORT = 5000
RELOAD = False  

ALLOWED_TYPES = {"image/png", "image/jpeg", "image/jpg", "image/webp"}