from __future__ import annotations

import os
from functools import lru_cache

from sqlalchemy import create_engine
from sqlalchemy.orm import DeclarativeBase, sessionmaker


class Base(DeclarativeBase):
    pass


@lru_cache(maxsize=1)
def get_database_url() -> str:
    return os.getenv("DATABASE_URL", "sqlite:///./finhalb.db")


@lru_cache(maxsize=1)
def get_engine():
    connect_args = {}
    database_url = get_database_url()
    if database_url.startswith("sqlite"):
        connect_args = {"check_same_thread": False}
    return create_engine(database_url, pool_pre_ping=True, connect_args=connect_args)


SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=get_engine())


def init_db() -> None:
    from finhalb.src.storage.models import BenchmarkCaseResult, BenchmarkRun  # noqa: F401

    Base.metadata.create_all(bind=get_engine())
