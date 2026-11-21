import os
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, declarative_base
from dotenv import load_dotenv

load_dotenv()

# Default to local SQLite database if not specified
DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./campusops.db")

# Sync Engine (Universal for SQLite & PostgreSQL, used for audit logging & migrations)
sync_url = DATABASE_URL
if sync_url.startswith("postgresql+asyncpg://"):
    sync_url = sync_url.replace("postgresql+asyncpg://", "postgresql://")

connect_args = {"check_same_thread": False} if sync_url.startswith("sqlite") else {}
engine = create_engine(sync_url, echo=False, connect_args=connect_args)

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

# Async Engine (Supported when DATABASE_URL is an async Postgres URL or when aiosqlite is configured)
AsyncSessionLocal = None
if DATABASE_URL.startswith("postgresql+asyncpg://"):
    try:
        from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession
        async_engine = create_async_engine(DATABASE_URL, echo=False, future=True)
        AsyncSessionLocal = sessionmaker(
            async_engine, class_=AsyncSession, expire_on_commit=False
        )
    except Exception as e:
        print(f"Async Engine initialization note: {e}")

# Dependency to inject DB session into FastAPI routes
def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
