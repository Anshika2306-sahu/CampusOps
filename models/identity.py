from enum import IntEnum
from pydantic import BaseModel, Field

class AccessLevel(IntEnum):
    LEVEL_1_EXEC = 1    
    LEVEL_2_STAFF = 2   
    LEVEL_3_USER = 3    

class ChatRequest(BaseModel):
    session_id: str = Field(..., min_length=3)
    requested_action: str = Field(..., description="e.g., read_public_faq, approve_condonation")
    message: str = Field(..., min_length=1, max_length=2000)

class ChatResponse(BaseModel):
    session_id: str
    user_id: str
    access_level: int
    reply: str

