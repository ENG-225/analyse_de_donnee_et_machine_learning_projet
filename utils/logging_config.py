"""Journalisation dans un fichier tournant (logs/application.log).

Règle : les données de l'utilisateur ne sont jamais journalisées, seulement les événements et les erreurs.
"""
from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path

LOG_DIR = Path(__file__).resolve().parent.parent / "logs"
LOG_FILE = "application.log"
HANDLER_NAME = "analyse_eda_file"


def setup_logging(log_dir: Path = LOG_DIR, level: int = logging.INFO) -> logging.Logger:
    """Configure le journal une seule fois, même si Streamlit relance le script."""
    root = logging.getLogger()
    if any(handler.get_name() == HANDLER_NAME for handler in root.handlers):
        return root
    log_dir.mkdir(parents=True, exist_ok=True)
    handler = RotatingFileHandler(log_dir / LOG_FILE, maxBytes=2_000_000, backupCount=3, encoding="utf-8")
    handler.set_name(HANDLER_NAME)
    handler.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s"))
    root.addHandler(handler)
    root.setLevel(level)
    return root