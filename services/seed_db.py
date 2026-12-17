import logging
from typing import Optional
from sqlalchemy.orm import Session

try:
    from database import SessionLocal
    from models.db_models import RolePermission, User
    from services.security import hash_password
except ImportError:
    from campusops.database import SessionLocal
    from campusops.models.db_models import RolePermission, User
    from campusops.services.security import hash_password

logger = logging.getLogger(__name__)

DEFAULT_ROLES = [
    {"role_name": "HOD", "access_level": 1},
    {"role_name": "STAFF", "access_level": 2},
    {"role_name": "STUDENT", "access_level": 3},
]

DEFAULT_USERS = [
    {"username": "hod", "password": "admin123", "role_name": "HOD"},
    {"username": "student", "password": "std123", "role_name": "STUDENT"},
    {"username": "2024kuec2072", "password": "kuec2072", "role_name": "STUDENT"},
]


def seed_initial_users_and_roles(db: Optional[Session] = None) -> None:
    """
    Idempotently seeds default RBAC roles and initial test users.
    Safe to call on every application startup without creating duplicates.
    """
    owns_session = db is None
    session = SessionLocal() if owns_session else db

    try:
        role_map: dict[str, RolePermission] = {}

        # 1. Seed Roles
        for role_data in DEFAULT_ROLES:
            role = (
                session.query(RolePermission)
                .filter(RolePermission.role_name == role_data["role_name"])
                .first()
            )
            if not role:
                role = RolePermission(
                    role_name=role_data["role_name"],
                    access_level=role_data["access_level"],
                )
                session.add(role)
                session.flush()
                logger.info("Seeded role: %s (level %s)", role_data["role_name"], role_data["access_level"])
            role_map[role.role_name] = role

        # 2. Seed Users
        for user_data in DEFAULT_USERS:
            existing_user = (
                session.query(User)
                .filter(User.username == user_data["username"])
                .first()
            )
            if not existing_user:
                assigned_role = role_map[user_data["role_name"]]
                new_user = User(
                    username=user_data["username"],
                    password_hash=hash_password(user_data["password"]),
                    role_id=assigned_role.id,
                    is_active=True,
                )
                session.add(new_user)
                logger.info("Seeded user: %s with role %s", user_data["username"], user_data["role_name"])

        session.commit()
    except Exception as exc:
        session.rollback()
        logger.exception("Database seeding failed: %s", exc)
        raise
    finally:
        if owns_session:
            session.close()

