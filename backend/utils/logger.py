"""
=========================================
Neuralyn AI
logger.py

Central logger used across the backend.

Author: Ishan Kumar
=========================================
"""

import logging
import sys

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout)
    ]
)

logger = logging.getLogger("Neuralyn")