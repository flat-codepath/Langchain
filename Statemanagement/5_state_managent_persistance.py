import json
import os

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory


llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0
)

FILE_NAME = "chat_history.json"


# -----------------------------
# Load history from file
# -----------------------------
def load_history():

    if not os.path.exists(FILE_NAME):
        return {}

    with open(FILE_NAME, "r", encoding="utf-8") as file:
        return json.load(file)


# -----------------------------
# Save history to file
# -----------------------------
def save_history(store):

    data = {}

    for session_id, history in store.items():

        data[session_id] = [
            {
                "type": message.type,
                "content": message.content
            }
            for message in history.messages
        ]

    with open(FILE_NAME, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=4)


# -----------------------------
# Store histories
# -----------------------------
store = {}

saved_data = load_history()


# Convert saved JSON back to
# InMemoryChatMessageHistory
for session_id, messages in saved_data.items():

    history = InMemoryChatMessageHistory()

    for message in messages:

        if message["type"] == "human":
            history.add_user_message(message["content"])

        elif message["type"] == "ai":
            history.add_ai_message(message["content"])

    store[session_id] = history


# -----------------------------
# Get session history
# -----------------------------
def get_session_history(session_id):

    if session_id not in store:
        store[session_id] = InMemoryChatMessageHistory()

    return store[session_id]


# -----------------------------
# RunnableWithMessageHistory
# -----------------------------
chat = RunnableWithMessageHistory(
    llm,
    get_session_history
)


# -----------------------------
# Chat
# -----------------------------
while True:

    question = input("\nYou: ")

    if question.lower() == "exit":
        break

    response = chat.invoke(
        question,
        config={
            "configurable": {
                "session_id": "user_1"
            }
        }
    )

    print("AI:", response.content)

    # Save after every conversation
    save_history(store)