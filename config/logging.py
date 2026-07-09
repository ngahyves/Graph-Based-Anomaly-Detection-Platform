# config/logging.py

import sys
from pathlib import Path
import json
import yaml
import logging
import logging.config
from logging.handlers import RotatingFileHandler

# Setting up the logging configuration
def get_logger(name: str="aml_network_platform", config_path: str = "config/config.yaml"):
    """
    Create a structured logger with:
    - Console output
    - Rotating file handler
    - JSON formatting
    - No duplicate handlers
    """
    # 1-Load YAML config
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    # ---Gather log configuration and create if don't exist the log folder---
    logs_dir = Path(config["paths"]["logs_dir"])
    logs_dir.mkdir(parents=True, exist_ok=True)

    #---Create the log file et defining the log level---
    log_file = logs_dir / "pipeline.log"
    log_level = config["logging"]["level"]

    #Allowing many logs in the project
    logger = logging.getLogger(name)
    logger.setLevel(log_level)

    # Avoid duplicate handlers
    if logger.hasHandlers():
        return logger

    # JSON formatter
    class JsonFormatter(logging.Formatter):
        def format(self, record):
            log_record = {
                "timestamp": self.formatTime(record, "%Y-%m-%d %H:%M:%S"),
                "level": record.levelname,
                "logger": record.name,
                "module": record.module,
                "function": record.funcName,
                "message": record.getMessage(),
            }
            # Merge extra fields
            for key, value in record.__dict__.items():
                if key not in log_record and not key.startswith("_"):
                    log_record[key] = value
            return json.dumps(log_record)

    formatter = JsonFormatter()

    # Console handler
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(log_level)
    ch.setFormatter(formatter)

    # Rotating file handler
    fh = RotatingFileHandler(
        log_file,
        maxBytes=1_000_000, #size
        backupCount=5,
        encoding="utf-8"
    )
    fh.setLevel(log_level)
    fh.setFormatter(formatter)

    logger.addHandler(ch)
    logger.addHandler(fh)

    return logger