from fastapi import HTTPException, status
import re

# Banned keywords list to prevent prompt injection and out-of-bounds requests
BANNED_KEYWORDS = [
    r"\b(write code|python|c\+\+|java|html)\b",
    r"\b(homework|assignment|solve|math|physics|chemistry)\b",
    r"\b(recipe|cooking|cook|food review)\b",
    r"\b(movie|song|joke|weather|tv show|netflix|entertainment|review)\b",
    r"\b(politics|election|bjp|congress|modi|rahul|vote)\b",
    r"\b(i like you|love you|what do you like|marry me|are you single)\b",
    r"\b(idiot|stupid|dumb|hate|fuck|shit)\b"
]

def check_semantic_boundaries(message: str):
    """
    Blocks the request before hitting the LLM if any banned keyword is detected.
    """
    message_lower = message.lower()
    
    for pattern in BANNED_KEYWORDS:
        if re.search(pattern, message_lower):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Guardrail Block: CampusOps AI strictly handles university operations. Entertainment, politics, casual chatting, academics, or abusive language are not allowed."
            )

