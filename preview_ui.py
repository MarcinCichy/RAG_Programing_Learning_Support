"""Isolated UI preview: synthetic data in memory, no RAG imports, files, API keys or API calls."""
import argparse
from copy import deepcopy

from flask import Flask, jsonify, render_template, request


DEMO_MESSAGES = [{
    "user": "Jak poruszać żabą za pomocą strzałek w grze Frogger?",
    "bot": "Zacznijmy od małego kroku. Pozycję żaby opisują dwie współrzędne: x i y.\n\n"
           "Gdy gracz naciśnie strzałkę, zmieniamy odpowiednią współrzędną. Na przykład:\n\n"
           "```python\ndef on_key_down(key):\n    if key == keys.LEFT:\n        frog.x -= 40\n    elif key == keys.RIGHT:\n        frog.x += 40\n```\n\n"
           "Liczba 40 oznacza długość jednego skoku. Spróbuj zmienić ją na 20 i zobacz, jak porusza się żaba."
}]


def create_preview_app():
    preview = Flask(__name__)
    preview.config["TEMPLATES_AUTO_RELOAD"] = True
    conversations = {"1": deepcopy(DEMO_MESSAGES), "2": []}
    selected = None
    counter = 2

    @preview.get("/")
    def home():
        nonlocal selected
        conversation_view = request.args.get("view") == "conversation" and "1" in conversations
        selected = "1" if conversation_view else None
        return render_template("index.html", ui_state={
            "conversations": list(conversations), "currentConversation": "1" if conversation_view else None,
            "ai": {"state": "unavailable", "label": "Podgląd offline",
                   "description": "To podgląd wyglądu. API nie jest połączone, a wiadomości są wyłącznie demonstracyjne."},
            "model": "gpt-4o-mini · DEMO", "preview": True,
            "demoMessages": conversations["1"] if conversation_view and "1" in conversations else [],
        })

    @preview.post("/new_conversation")
    def new():
        nonlocal selected, counter
        counter += 1
        selected = str(counter)
        conversations[selected] = []
        return jsonify(conversation_id=selected, conversations=list(conversations))

    @preview.post("/load_conversation")
    def load():
        nonlocal selected
        selected = request.json.get("conversation_id")
        return jsonify(conversation_id=selected, messages=conversations.get(selected, []))

    @preview.post("/delete_conversation")
    def delete():
        nonlocal selected
        identifier = request.json.get("conversation_id")
        conversations.pop(identifier, None)
        if selected == identifier:
            selected = None
        return jsonify(status="deleted", conversation_id=identifier, conversations=list(conversations))

    @preview.post("/reset")
    def reset():
        if selected in conversations:
            conversations[selected] = []
        return jsonify(status="reset")

    @preview.post("/ask")
    def ask():
        return jsonify(question=request.form.get("question", ""),
                       answer="To podgląd demonstracyjny bez API. Nie wysłano pytania do OpenAI ani nie zapisano tej wymiany."), 503

    @preview.post("/exit")
    def exit_preview():
        return jsonify(message="Zakończono sesję demonstracyjną.", conversation_count=len(conversations),
                       questions_asked=0, openai_balance="Niedostępne w podglądzie")

    return preview


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=5011)
    create_preview_app().run(host="127.0.0.1", port=parser.parse_args().port, debug=False, load_dotenv=False)
