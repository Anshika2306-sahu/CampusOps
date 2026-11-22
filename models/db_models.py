import uuid
from sqlalchemy import Column, String, Integer, Boolean, DateTime, ForeignKey
from sqlalchemy.sql import func
from sqlalchemy.orm import relationship

try:
    from database import Base
except ImportError:
    from campusops.database import Base


class RolePermission(Base):
    __tablename__ = "role_permissions"

    id = Column(
        String(36),
        primary_key=True,
        default=lambda: str(uuid.uuid4()),
        nullable=False,
    )
    role_name = Column(String(50), unique=True, nullable=False, index=True)
    access_level = Column(Integer, nullable=False)

    users = relationship("User", back_populates="role")

    def __repr__(self) -> str:
        return f"<RolePermission(role_name={self.role_name!r}, access_level={self.access_level!r})>"


class User(Base):
    __tablename__ = "users"

    id = Column(
        String(36),
        primary_key=True,
        default=lambda: str(uuid.uuid4()),
        nullable=False,
    )
    username = Column(String(100), unique=True, nullable=False, index=True)
    password_hash = Column(String(255), nullable=False)
    role_id = Column(
        String(36),
        ForeignKey("role_permissions.id"),
        nullable=False,
        index=True,
    )
    is_active = Column(Boolean, default=True, nullable=False)
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)

    role = relationship("RolePermission", back_populates="users")

    def __repr__(self) -> str:
        return f"<User(username={self.username!r}, is_active={self.is_active!r})>"
