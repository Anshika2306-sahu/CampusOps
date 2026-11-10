import os
import google.generativeai as genai
from dotenv import load_dotenv

# Load environment variables from .env (for local development)
load_dotenv()

# Configure Gemini API
api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    print("WARNING: GEMINI_API_KEY is missing in environment variables!")

if api_key:
    genai.configure(api_key=api_key)

# Initialize the model 
model = genai.GenerativeModel('gemini-1.5-flash')

async def get_gemini_response(prompt: str) -> str:
    """
    Sends the fully constructed, secure prompt to Gemini Flash.
    Uses generate_content_async to ensure FastAPI remains non-blocking.
    """
    try:
        response = await model.generate_content_async(prompt)
        return response.text
    except Exception as e:
        return f"AI Generation Error: {str(e)}"

