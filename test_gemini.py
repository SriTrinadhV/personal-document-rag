import os
import sys

from dotenv import load_dotenv
from google import genai

MODEL_NAME = "gemini-3.5-flash"


def main():
    load_dotenv()

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key or api_key == "PASTE_YOUR_API_KEY_HERE":
        print("Error: GEMINI_API_KEY is missing. Set it in your .env file before running this script.")
        sys.exit(1)

    client = genai.Client(api_key=api_key)

    response = client.models.generate_content(
        model=MODEL_NAME,
        contents="Explain what an API is in two simple sentences.",
    )

    print(response.text)


if __name__ == "__main__":
    main()
