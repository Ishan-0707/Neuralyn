"""
=========================================
Neuralyn AI
query_schema.py

Incoming user query schema.

Author: Ishan Kumar
=========================================
"""

from pydantic import BaseModel, Field, field_validator
from typing import Literal
import re


class QueryRequest(BaseModel):

    query: str = Field(
        min_length=1,
        max_length=5000,
        description="The question to send through the research pipeline."
    )
    project_id: int | None = Field(default=None, ge=1)
    depth: Literal["fast", "deep"] = "deep"
    domain_focus: list[str] = Field(default_factory=list, max_length=10)

    @field_validator("query")
    @classmethod
    def query_must_not_be_blank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Query must not be blank.")
        return value

    @field_validator("domain_focus")
    @classmethod
    def domains_must_be_valid_hosts(cls, domains: list[str]) -> list[str]:
        normalized = []
        for value in domains:
            domain = value.strip().lower().rstrip(".")
            if (
                len(domain) > 253
                or not re.fullmatch(
                    r"(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z]{2,63}",
                    domain,
                )
            ):
                raise ValueError("Domain focus entries must be valid host names.")
            if domain not in normalized:
                normalized.append(domain)
        return normalized


class ProjectCreateRequest(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    description: str | None = Field(default=None, max_length=2000)

    @field_validator("name")
    @classmethod
    def project_name_must_not_be_blank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Project name must not be blank.")
        return value

    @field_validator("description")
    @classmethod
    def normalize_description(cls, value: str | None) -> str | None:
        if value is None:
            return None
        value = value.strip()
        return value or None