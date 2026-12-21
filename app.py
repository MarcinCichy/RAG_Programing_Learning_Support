import json
from flask import Flask, render_template, request, jsonify
import os
import re
from pathlib import Path
from ai_service import answer_question, availability
from rag_engine import bounded_history, question_error, openai_model
from api_usage import snapshot as usage_snapshot

app = Flask(__name__)


@app.get("/api/usage")
def api_usage_status():
    response = jsonify(usage_snapshot())
    response.headers["Cache-Control"] = "no-store"
    return response

CONVERSATIONS_FILE = os.getenv("RAG_CONVERSATIONS_FILE", "conversations.json")

def load_conversations():
    try:
        with open(CONVERSATIONS_FILE, "r", encoding="utf-8") as file:
            return json.load(file)
    except FileNotFoundError:
        return {}

def save_conversations():
    path = Path(CONVERSATIONS_FILE)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with open(temporary, "w", encoding="utf-8") as file:
        json.dump(conversations, file, indent=4)
    os.replace(temporary, path)

conversations = load_conversations()
current_conversation_id = None

@app.route("/")
def home():
    """Strona główna."""
    # Przekazujemy do szablonu listę konwersacji oraz aktualnie wybraną konwersację
    unavailable = availability()
    model = openai_model()
    safe_model = model if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,79}", model) and not model.startswith("sk-") else None
    return render_template("index.html", ui_state={
        "conversations": list(conversations.keys()),
        "currentConversation": current_conversation_id,
        "ai": {"state": "unavailable" if unavailable else "available",
               "label": "Niedostępny" if unavailable else "Skonfigurowany",
               "description": unavailable or "Konfiguracja jest obecna. Działanie AI zostanie sprawdzone przy pytaniu."},
        "model": safe_model, "preview": False,
        "usage": usage_snapshot(),
    })

@app.route("/new_conversation", methods=["POST"])
def new_conversation():
    global current_conversation_id
    current_conversation_id = str(max((int(key) for key in conversations if key.isdigit()), default=0) + 1)
    while current_conversation_id in conversations:
        current_conversation_id = str(int(current_conversation_id) + 1)
    conversations[current_conversation_id] = []
    save_conversations()
    return jsonify({"conversation_id": current_conversation_id, "conversations": list(conversations.keys())})

@app.route("/load_conversation", methods=["POST"])
def load_conversation():
    global current_conversation_id
    conversation_id = request.json.get("conversation_id")
    current_conversation_id = conversation_id
    messages = conversations.get(conversation_id, [])
    return jsonify({"conversation_id": conversation_id, "messages": messages})

@app.route("/delete_conversation", methods=["POST"])
def delete_conversation():
    global conversations
    conversation_id = request.json.get("conversation_id")
    if conversation_id in conversations:
        del conversations[conversation_id]
        save_conversations()
    return jsonify({"status": "deleted", "conversation_id": conversation_id, "conversations": list(conversations.keys())})

@app.route("/ask", methods=["POST"])
def ask_question():
    global current_conversation_id
    user_question = request.form.get("question", "")
    error = question_error(user_question)
    if error:
        return jsonify({"question": user_question, "answer": error}), 400

    # Bind context and persistence to the same conversation even if selection changes while AI runs.
    conversation_id = current_conversation_id
    conversation = conversations.get(conversation_id)
    history = bounded_history(conversation)
    result = answer_question(user_question, history=history)
    if not result.success:
        return jsonify({"question": user_question, "answer": result.answer}), result.http_status
    answer = result.answer

    if conversation is not None and conversations.get(conversation_id) is conversation:
        conversation.append({"user": user_question, "bot": answer})
        try:
            save_conversations()
        except OSError:
            # Atomic file replacement preserves the previous file; also roll back memory.
            conversation.pop()
            return jsonify({"question": user_question,
                            "answer": "Nie udało się zapisać rozmowy. Spróbuj ponownie."}), 503

    return jsonify({"question": user_question, "answer": answer})

@app.route("/reset", methods=["POST"])
def reset_chat():
    global current_conversation_id
    if current_conversation_id in conversations:
        conversations[current_conversation_id] = []
        save_conversations()
    return jsonify({"status": "reset"})

def get_openai_balance():
    return "Niedost\u0119pne (aplikacja nie pobiera salda)"

@app.route("/exit", methods=["POST"])
def exit_app():
    summary = {
        "message": "Aplikacja została zamknięta. Dziękujemy za korzystanie z RAG!",
        "conversation_count": len(conversations),
        "questions_asked": sum(len(conv) for conv in conversations.values()),
        "openai_balance": get_openai_balance()
    }
    response = jsonify(summary)
    response.status_code = 200

    def shutdown_server():
        func = request.environ.get('werkzeug.server.shutdown')
        if func:
            func()
    shutdown_server()

    return response

if __name__ == "__main__":
    app.run(host='0.0.0.0', port=5010)
