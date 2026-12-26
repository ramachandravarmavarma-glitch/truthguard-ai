import os
from dotenv import load_dotenv

# Load environment variables from .env if present
load_dotenv()

class Config:
    """Application configuration settings.

    All values are read from environment variables with sensible defaults.
    """

    # Flask settings
    SECRET_KEY = os.getenv('SECRET_KEY', 'dev-secret-key')
    DEBUG = os.getenv('FLASK_DEBUG', '1') == '1'
    TESTING = os.getenv('FLASK_TESTING', '0') == '1'

    # Database (SQLite instance folder)
    BASE_DIR = os.path.abspath(os.path.dirname(__file__))
    INSTANCE_PATH = os.path.join(BASE_DIR, 'instance')
    DATABASE = os.path.join(INSTANCE_PATH, 'truthguard.db')

    # Upload settings
    UPLOAD_FOLDER = os.path.join(BASE_DIR, 'data', 'raw')
    ALLOWED_EXTENSIONS = {'csv'}
    MAX_CONTENT_LENGTH = 5 * 1024 * 1024  # 5 MB

    # Model artifact paths
    MODELS_DIR = os.path.join(BASE_DIR, 'models')
    MODEL_FILE = os.path.join(MODELS_DIR, 'mlp_model.joblib')
    VECTORIZER_FILE = os.path.join(MODELS_DIR, 'tfidf_vectorizer.joblib')
    METADATA_FILE = os.path.join(MODELS_DIR, 'model_metadata.json')

    # Misc
    LOGGING_LEVEL = os.getenv('LOGGING_LEVEL', 'INFO')
