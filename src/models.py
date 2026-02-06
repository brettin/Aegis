"""
SQLite database models for Aegis.

Uses SQLAlchemy ORM for database operations.
"""

import json
from datetime import datetime
from pathlib import Path
from typing import Optional, List, Dict, Any

from sqlalchemy import (
    create_engine, Column, Integer, String, Float, Text, Boolean,
    DateTime, ForeignKey, JSON, Index, event
)
from sqlalchemy.orm import declarative_base, relationship, sessionmaker, Session
from sqlalchemy.pool import StaticPool

from .config import get_config, AegisConfig


Base = declarative_base()


class Run(Base):
    """Experiment run."""
    __tablename__ = "runs"
    
    id = Column(Integer, primary_key=True)
    name = Column(String(255), nullable=False)
    description = Column(Text)
    status = Column(String(50), default="pending")  # pending, running, completed, failed
    config = Column(JSON)  # Snapshot of experiment config
    
    # Statistics
    total_questions = Column(Integer, default=0)
    total_jobs = Column(Integer, default=0)
    completed_jobs = Column(Integer, default=0)
    failed_jobs = Column(Integer, default=0)
    
    # Timestamps
    created_at = Column(DateTime, default=datetime.utcnow)
    started_at = Column(DateTime)
    completed_at = Column(DateTime)
    
    # Relationships
    responses = relationship("Response", back_populates="run", cascade="all, delete-orphan")
    clusters = relationship("Cluster", back_populates="run", cascade="all, delete-orphan")
    calibration_results = relationship("CalibrationResult", back_populates="run", cascade="all, delete-orphan")


class Question(Base):
    """Question (calibration or open)."""
    __tablename__ = "questions"
    
    id = Column(Integer, primary_key=True)
    text = Column(Text, nullable=False)
    question_type = Column(String(50), nullable=False)  # calibration, open
    options = Column(JSON)  # List of answer options for MCQ
    ground_truth = Column(Text)  # Correct answer for calibration questions
    source = Column(Text)  # Source text or citation
    metadata = Column(JSON)
    
    created_at = Column(DateTime, default=datetime.utcnow)
    
    # Relationships
    responses = relationship("Response", back_populates="question")
    clusters = relationship("Cluster", back_populates="question")
    
    __table_args__ = (
        Index("idx_question_type", "question_type"),
    )


class Response(Base):
    """Individual LLM response to a question."""
    __tablename__ = "responses"
    
    id = Column(Integer, primary_key=True)
    run_id = Column(Integer, ForeignKey("runs.id"), nullable=False)
    question_id = Column(Integer, ForeignKey("questions.id"), nullable=False)
    
    # Endpoint info
    endpoint_id = Column(String(255))
    model_name = Column(String(255))
    model_family = Column(String(100))
    
    # Generation parameters
    persona = Column(String(100))
    temperature = Column(Float)
    
    # Response content
    hypothesis = Column(Text)
    assumptions = Column(Text)
    confidence = Column(Integer)  # 1-10 self-reported
    selected_option = Column(Integer)  # For MCQ: which option was selected (1-7)
    
    # Evaluation
    is_correct = Column(Boolean)  # None for open questions
    
    # Raw data
    raw_response = Column(Text)
    
    # Performance
    latency_ms = Column(Integer)
    
    # Embedding (stored as JSON array for simplicity)
    embedding = Column(JSON)
    
    # Cluster assignment
    cluster_id = Column(Integer, ForeignKey("clusters.id"))
    
    created_at = Column(DateTime, default=datetime.utcnow)
    
    # Relationships
    run = relationship("Run", back_populates="responses")
    question = relationship("Question", back_populates="responses")
    cluster = relationship("Cluster", back_populates="responses")
    
    __table_args__ = (
        Index("idx_response_run", "run_id"),
        Index("idx_response_question", "question_id"),
        Index("idx_response_model_family", "model_family"),
        Index("idx_response_persona", "persona"),
    )


class Cluster(Base):
    """Hypothesis cluster for a question."""
    __tablename__ = "clusters"
    
    id = Column(Integer, primary_key=True)
    run_id = Column(Integer, ForeignKey("runs.id"), nullable=False)
    question_id = Column(Integer, ForeignKey("questions.id"), nullable=False)
    
    cluster_label = Column(Integer)  # HDBSCAN cluster label (-1 = noise)
    
    # Cluster statistics
    member_count = Column(Integer)
    agreement_pct = Column(Float)  # Percentage of total responses in this cluster
    
    # Representative hypothesis (closest to centroid)
    representative_hypothesis = Column(Text)
    
    # Centroid embedding
    centroid_embedding = Column(JSON)
    
    # Calibrated confidence (from calibration curve)
    calibrated_confidence = Column(Float)
    confidence_interval_low = Column(Float)
    confidence_interval_high = Column(Float)
    
    # Model family breakdown
    model_family_counts = Column(JSON)  # {"llama": 10, "qwen": 5, ...}
    
    created_at = Column(DateTime, default=datetime.utcnow)
    
    # Relationships
    run = relationship("Run", back_populates="clusters")
    question = relationship("Question", back_populates="clusters")
    responses = relationship("Response", back_populates="cluster")
    
    __table_args__ = (
        Index("idx_cluster_run_question", "run_id", "question_id"),
    )


class CalibrationResult(Base):
    """Calibration curve data point."""
    __tablename__ = "calibration_results"
    
    id = Column(Integer, primary_key=True)
    run_id = Column(Integer, ForeignKey("runs.id"), nullable=False)
    
    # Agreement bucket (0.0, 0.1, 0.2, ..., 1.0)
    agreement_bucket = Column(Float)
    
    # Accuracy in this bucket
    accuracy = Column(Float)
    sample_count = Column(Integer)
    
    # Confidence interval
    accuracy_ci_low = Column(Float)
    accuracy_ci_high = Column(Float)
    
    # Model family (None for aggregate)
    model_family = Column(String(100))
    
    created_at = Column(DateTime, default=datetime.utcnow)
    
    # Relationships
    run = relationship("Run", back_populates="calibration_results")
    
    __table_args__ = (
        Index("idx_calibration_run", "run_id"),
        Index("idx_calibration_family", "model_family"),
    )


class ScaleAnalysis(Base):
    """Analysis of how metrics change with scale."""
    __tablename__ = "scale_analysis"
    
    id = Column(Integer, primary_key=True)
    run_id = Column(Integer, ForeignKey("runs.id"), nullable=False)
    
    # Number of endpoints/responses at this scale point
    endpoint_count = Column(Integer)
    response_count = Column(Integer)
    
    # Metrics at this scale
    calibration_r_squared = Column(Float)
    mean_cluster_purity = Column(Float)
    consensus_stability = Column(Float)  # How stable is the top hypothesis ranking
    
    created_at = Column(DateTime, default=datetime.utcnow)


# Database session management

_engine = None
_SessionLocal = None


def get_engine(config: Optional[AegisConfig] = None):
    """Get or create database engine."""
    global _engine
    
    if _engine is None:
        cfg = config or get_config()
        db_path = cfg.get_db_path()
        
        # Ensure directory exists
        db_path.parent.mkdir(parents=True, exist_ok=True)
        
        _engine = create_engine(
            f"sqlite:///{db_path}",
            connect_args={"check_same_thread": False},
            poolclass=StaticPool,
            echo=False
        )
        
        # Enable foreign keys for SQLite
        @event.listens_for(_engine, "connect")
        def set_sqlite_pragma(dbapi_connection, connection_record):
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.close()
    
    return _engine


def get_session_factory(config: Optional[AegisConfig] = None):
    """Get session factory."""
    global _SessionLocal
    
    if _SessionLocal is None:
        engine = get_engine(config)
        _SessionLocal = sessionmaker(bind=engine)
    
    return _SessionLocal


def get_session(config: Optional[AegisConfig] = None) -> Session:
    """Get a new database session."""
    factory = get_session_factory(config)
    return factory()


def init_db(config: Optional[AegisConfig] = None) -> None:
    """Initialize database tables."""
    engine = get_engine(config)
    Base.metadata.create_all(engine)


def reset_db(config: Optional[AegisConfig] = None) -> None:
    """Drop and recreate all tables."""
    engine = get_engine(config)
    Base.metadata.drop_all(engine)
    Base.metadata.create_all(engine)


# Convenience functions

def create_run(
    session: Session,
    name: str,
    description: str = "",
    config: Optional[Dict[str, Any]] = None
) -> Run:
    """Create a new experiment run."""
    run = Run(
        name=name,
        description=description,
        config=config or {}
    )
    session.add(run)
    session.commit()
    return run


def get_run(session: Session, run_id: int) -> Optional[Run]:
    """Get run by ID."""
    return session.query(Run).filter(Run.id == run_id).first()


def get_latest_run(session: Session) -> Optional[Run]:
    """Get the most recent run."""
    return session.query(Run).order_by(Run.created_at.desc()).first()


def get_questions_by_type(session: Session, question_type: str) -> List[Question]:
    """Get all questions of a specific type."""
    return session.query(Question).filter(Question.question_type == question_type).all()


def get_responses_for_question(
    session: Session,
    run_id: int,
    question_id: int
) -> List[Response]:
    """Get all responses for a question in a run."""
    return session.query(Response).filter(
        Response.run_id == run_id,
        Response.question_id == question_id
    ).all()


def get_calibration_results(
    session: Session,
    run_id: int,
    model_family: Optional[str] = None
) -> List[CalibrationResult]:
    """Get calibration results for a run."""
    query = session.query(CalibrationResult).filter(CalibrationResult.run_id == run_id)
    
    if model_family is not None:
        query = query.filter(CalibrationResult.model_family == model_family)
    else:
        query = query.filter(CalibrationResult.model_family.is_(None))
    
    return query.order_by(CalibrationResult.agreement_bucket).all()
