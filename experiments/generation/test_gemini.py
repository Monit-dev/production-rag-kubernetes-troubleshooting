
import os
from dotenv import load_dotenv

# Load environment variables from .env
load_dotenv()

# Read the Gemini API key
api_key = os.getenv("GEMINI_API_KEY")

# Verify that the key exists
if api_key:
    print("Gemini API key loaded successfully!")
    print("API key length:", len(api_key))
else:
    print("Gemini API key not found. Check your .env file.")
