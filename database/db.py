import os
from sqlalchemy import create_engine, Column, Integer, String, Float, DateTime, Text, Boolean
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker
from datetime import datetime
from flask_login import UserMixin

# Base directory for instance (SQLite DB)
BASE_DIR = os.path.abspath(os.path.dirname(__file__))
INSTANCE_PATH = os.path.join(BASE_DIR, '..', 'instance')
DB_PATH = os.path.join(INSTANCE_PATH, 'truthguard.db')

# Ensure instance folder exists
os.makedirs(INSTANCE_PATH, exist_ok=True)

engine = create_engine(f'sqlite:///{DB_PATH}', echo=False, future=True)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

class Prediction(Base):
    __tablename__ = 'predictions'
    id = Column(Integer, primary_key=True, index=True)
    text = Column(Text, nullable=False)
    prediction = Column(Integer, nullable=False)  # 0 = real, 1 = fake
    real_probability = Column(Float, nullable=False)
    fake_probability = Column(Float, nullable=False)
    confidence = Column(Float, nullable=False)
    model_name = Column(String(64), nullable=False)
    model_version = Column(String(32), nullable=True)
    timestamp = Column(DateTime, default=datetime.utcnow)

class TrainingRun(Base):
    __tablename__ = 'training_runs'
    id = Column(Integer, primary_key=True, index=True)
    model_name = Column(String(64), nullable=False)
    accuracy = Column(Float, nullable=False)
    precision = Column(Float, nullable=False)
    recall = Column(Float, nullable=False)
    f1_score = Column(Float, nullable=False)
    training_time = Column(Float, nullable=False)  # seconds
    dataset_size = Column(Integer, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow)

class DatasetInfo(Base):
    __tablename__ = 'datasets'
    id = Column(Integer, primary_key=True, index=True)
    filename = Column(String(128), nullable=False)
    records = Column(Integer, nullable=False)
    real_count = Column(Integer, nullable=False)
    fake_count = Column(Integer, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow)

class User(UserMixin, Base):
    __tablename__ = 'users'
    id = Column(Integer, primary_key=True, index=True)
    username = Column(String(64), unique=True, nullable=False, index=True)
    password_hash = Column(String(128), nullable=False)
    is_active = Column(Boolean, default=True)
    created_at = Column(DateTime, default=datetime.utcnow)

def init_db():
    """Create all tables if they do not exist."""
    Base.metadata.create_all(bind=engine)

# Utility to get DB session (as context manager)
from contextlib import contextmanager

@contextmanager
def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
