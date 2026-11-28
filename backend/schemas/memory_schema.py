"""
=========================================
Neuralyn AI
memory_schema.py

Memory object schema.

Author: Ishan Kumar
=========================================
"""

from pydantic import BaseModel
from typing import Optional
from datetime import datetime


class MemoryRecord(BaseModel):

    query: str

    response: str

    timestamp: datetime

    source: Optional[str] = None