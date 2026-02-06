"""
Configuration management for Aegis.
"""

import os
import yaml
from pathlib import Path
from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class RedisConfig:
    host: str = "localhost"
    port: int = 6379
    db: int = 0
    key_prefix: str = ""


@dataclass
class DatabaseConfig:
    path: str = "db/aegis.db"


@dataclass
class ServiceRegistryConfig:
    service_type: str = "vllm-inference"
    heartbeat_timeout: int = 60


@dataclass
class ExperimentConfig:
    temperatures: List[float] = field(default_factory=lambda: [0.3, 0.7, 1.0])
    personas: List[str] = field(default_factory=lambda: ["mechanistic", "skeptical", "evolutionary", "clinical"])
    max_retries: int = 3
    request_timeout: int = 120
    batch_size: int = 10


@dataclass
class AnalysisConfig:
    embedding_model: str = "all-MiniLM-L6-v2"
    min_cluster_size: int = 5
    calibration_bins: int = 10


@dataclass
class DashboardConfig:
    refresh_interval: int = 5
    host: str = "0.0.0.0"
    port: int = 8501


@dataclass
class AegisConfig:
    redis: RedisConfig = field(default_factory=RedisConfig)
    database: DatabaseConfig = field(default_factory=DatabaseConfig)
    service_registry: ServiceRegistryConfig = field(default_factory=ServiceRegistryConfig)
    experiment: ExperimentConfig = field(default_factory=ExperimentConfig)
    analysis: AnalysisConfig = field(default_factory=AnalysisConfig)
    dashboard: DashboardConfig = field(default_factory=DashboardConfig)
    
    # Base path for resolving relative paths
    base_path: Path = field(default_factory=lambda: Path.cwd())

    def get_db_path(self) -> Path:
        """Get absolute database path."""
        db_path = Path(self.database.path)
        if db_path.is_absolute():
            return db_path
        return self.base_path / db_path


def load_config(config_path: Optional[str] = None) -> AegisConfig:
    """
    Load configuration from YAML file.
    
    Args:
        config_path: Path to config file. If None, looks for config.yaml in current directory.
    
    Returns:
        AegisConfig object
    """
    if config_path is None:
        # Look for config.yaml in current directory or parent directories
        search_paths = [
            Path.cwd() / "config.yaml",
            Path(__file__).parent.parent / "config.yaml",
        ]
        for path in search_paths:
            if path.exists():
                config_path = str(path)
                break
    
    if config_path is None or not Path(config_path).exists():
        # Return default config
        return AegisConfig()
    
    with open(config_path, 'r') as f:
        data = yaml.safe_load(f) or {}
    
    base_path = Path(config_path).parent.absolute()
    
    return AegisConfig(
        redis=RedisConfig(**data.get('redis', {})),
        database=DatabaseConfig(**data.get('database', {})),
        service_registry=ServiceRegistryConfig(**data.get('service_registry', {})),
        experiment=ExperimentConfig(**data.get('experiment', {})),
        analysis=AnalysisConfig(**data.get('analysis', {})),
        dashboard=DashboardConfig(**data.get('dashboard', {})),
        base_path=base_path,
    )


# Global config instance (lazy loaded)
_config: Optional[AegisConfig] = None


def get_config() -> AegisConfig:
    """Get the global config instance."""
    global _config
    if _config is None:
        _config = load_config()
    return _config


def set_config(config: AegisConfig) -> None:
    """Set the global config instance."""
    global _config
    _config = config
