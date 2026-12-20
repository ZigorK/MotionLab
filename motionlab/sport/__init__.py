"""Локальный разбор упражнений. Время в секундах от первого PTS видео."""

import sys
from pathlib import Path

VERSION = "sport-1.1"
ROOT = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parents[2]))
