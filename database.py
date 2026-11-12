import os
from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker
from dotenv import load_dotenv

load_dotenv()

DATABASE_URL = os.getenv("DATABASE_URL")
if not DATABASE_URL:
    print("WARNING: DATABASE_URL is missing in .env!")

# Create Async Engine
engine = create_async_engine(DATABASE_URL, echo=False, future=True)

# Create Async Session Local
AsyncSessionLocal = sessionmaker(
    engine, class_=AsyncSession, expire_on_commit=False
)

Base = declarative_base()

# Dependency to inject DB session into FastAPI routes
async def get_db():
    async with AsyncSessionLocal() as session:
        yield session

