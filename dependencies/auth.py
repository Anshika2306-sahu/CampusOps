import jwt
from fastapi import Header, HTTPException
from models.identity import AccessLevel

# Production mein ye secret `.env` file mein chhupa hota hai
SECRET_KEY = "campusops_super_secret_key"
ALGORITHM = "HS256"

async def get_current_user(authorization: str = Header(None)) -> dict:
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Token missing or format invalid!")
    
    token = authorization.replace("Bearer ", "")
    
    try:
        # ASLI JWT MAGIC: Yahan token decode aur verify ho raha hai
        payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
        
        # Token ke andar se data nikala
        return {
            "user_id": payload.get("sub"),       # 'sub' (subject) standard JWT key hai user_id ke liye
            "level": payload.get("level")
        }
        
    except jwt.ExpiredSignatureError:
        raise HTTPException(status_code=401, detail="Token expire ho gaya hai. Dobara login karo.")
    except jwt.InvalidTokenError:
        raise HTTPException(status_code=401, detail="Fake Token pakda gaya! Bhaag yahan se.")
