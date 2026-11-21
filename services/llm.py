import os
from dotenv import load_dotenv
from google import genai

# Load environment variables from .env
load_dotenv()

# Configure Gemini API using modern google-genai SDK
api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    print("WARNING: GEMINI_API_KEY is missing in environment variables!")

client = genai.Client(api_key=api_key) if api_key else None

async def get_gemini_response(prompt: str) -> str:
    """
    Sends the fully constructed, secure prompt to Gemini Flash.
    Uses modern asynchronous google.genai client for high performance.
    """
    if not client:
        return "AI Generation Error: GEMINI_API_KEY is missing in environment variables!"
    try:
        response = await client.aio.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=prompt
        )
        return response.text
    except Exception as e:
        return f"AI Generation Error: {str(e)}"
