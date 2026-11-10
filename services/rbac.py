from fastapi import HTTPException, status
from models.identity import AccessLevel

ACTION_REQUIREMENTS = {
    "read_public_faq": AccessLevel.LEVEL_3_USER,
    "view_own_grades": AccessLevel.LEVEL_3_USER,
    "upload_attendance": AccessLevel.LEVEL_2_STAFF,
    "approve_condonation": AccessLevel.LEVEL_1_EXEC
}

def verify_hierarchical_permission(user_level: AccessLevel, action: str):
    if action not in ACTION_REQUIREMENTS:
        raise HTTPException(status_code=400, detail=f"Action '{action}' is not valid.")
    
    required_level = ACTION_REQUIREMENTS[action]
    user_level_val = user_level.value if hasattr(user_level, "value") else user_level
    
    if user_level_val > required_level.value:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=f"RBAC Block: You are Level {user_level_val}, but '{action}' needs Level {required_level.value}."
        )
