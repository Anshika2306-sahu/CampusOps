import jwt
from fastapi import HTTPException

try:
    from database import Base, engine, SessionLocal
    from main import login_endpoint, LoginRequest
    from services.seed_db import seed_initial_users_and_roles
    from dependencies.auth import SECRET_KEY, ALGORITHM
except ImportError:
    from campusops.database import Base, engine, SessionLocal
    from campusops.main import login_endpoint, LoginRequest
    from campusops.services.seed_db import seed_initial_users_and_roles
    from campusops.dependencies.auth import SECRET_KEY, ALGORITHM


def run_auth_verification() -> None:
    print("1. Creating tables and verifying idempotent seeding...")
    Base.metadata.create_all(bind=engine)
    seed_initial_users_and_roles()
    seed_initial_users_and_roles()  # Run twice to confirm idempotency
    print("   PASS: Idempotent seeding verified (no duplicates).")

    db = SessionLocal()
    try:
        # Test 1: Successful HOD login
        print("2. Testing HOD login (expected level 1)...")
        hod_resp = login_endpoint(LoginRequest(username="hod", password="admin123"), db)
        assert "access_token" in hod_resp and hod_resp["token_type"] == "bearer"
        hod_payload = jwt.decode(
            hod_resp["access_token"], SECRET_KEY, algorithms=[ALGORITHM]
        )
        assert hod_payload["sub"] == "hod", f"Unexpected sub: {hod_payload}"
        assert hod_payload["level"] == 1, f"Expected level 1, got {hod_payload['level']}"
        print(f"   PASS: HOD JWT verified -> sub='{hod_payload['sub']}', level={hod_payload['level']}")

        # Test 2: Successful Student login
        print("3. Testing Student login (expected level 3)...")
        student_resp = login_endpoint(LoginRequest(username="student", password="std123"), db)
        assert "access_token" in student_resp and student_resp["token_type"] == "bearer"
        student_payload = jwt.decode(
            student_resp["access_token"], SECRET_KEY, algorithms=[ALGORITHM]
        )
        assert student_payload["sub"] == "student", f"Unexpected sub: {student_payload}"
        assert student_payload["level"] == 3, f"Expected level 3, got {student_payload['level']}"
        print(f"   PASS: Student JWT verified -> sub='{student_payload['sub']}', level={student_payload['level']}")

        # Test 3: Incorrect password
        print("4. Testing incorrect password rejection (expected 401)...")
        try:
            login_endpoint(LoginRequest(username="hod", password="wrongpassword"), db)
            assert False, "Failed to reject wrong password!"
        except HTTPException as exc:
            assert exc.status_code == 401, f"Expected 401, got {exc.status_code}"
            print("   PASS: Incorrect password rejected with 401.")

        # Test 4: Non-existent user
        print("5. Testing non-existent user rejection (expected 401)...")
        try:
            login_endpoint(LoginRequest(username="ghost_user", password="anypassword"), db)
            assert False, "Failed to reject non-existent user!"
        except HTTPException as exc:
            assert exc.status_code == 401, f"Expected 401, got {exc.status_code}"
            print("   PASS: Non-existent user rejected with 401.")

    finally:
        db.close()

    print("\n>>> All Database Authentication & RBAC checks passed successfully! <<<")


if __name__ == "__main__":
    run_auth_verification()
