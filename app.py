import os
from datetime import datetime
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()
client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))

def create_chat():
    today = datetime.now().strftime("%A, %B %d, %Y")
    return client.chats.create(
        model="gemini-3.5-flash-lite",
        config=types.GenerateContentConfig(
            system_instruction=(
                f"You are a sharp, helpful, and friendly personal AI assistant. "
                f"Today's date is {today}. "
                f"Give clear, practical answers, ask helpful follow-ups when needed, "
                f"and keep responses easy to read."
            )
        ),
    )

chat = create_chat()

print("AI Assistant ready! Commands: 'clear' to reset chat, 'exit' to quit.\n")

while True:
    user_input = input("You: ").strip()

    if not user_input:
        continue

    if user_input.lower() in ["exit", "quit"]:
        print("Goodbye!")
        break

    if user_input.lower() == "clear":
        chat = create_chat()
        print("\n[Conversation cleared]\n")
        continue

    try:
        response = chat.send_message(user_input)
        print(f"\nAI: {response.text}\n")
    except Exception as e:
        print(f"\n[Error: {e}]\n")
