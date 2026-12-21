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

DEMO_USAGE = {
    "day": {"requests": 3, "input": 5600, "output": 1400, "total": 7000,
            "unknown_usage": 1, "unpriced": 1, "cost_usd": "0.00168"},
    "month": {"requests": 32, "input": 96000, "output": 24000, "total": 120000,
              "unknown_usage": 1, "unpriced": 1, "cost_usd": "0.0288"},
    "last": {"at": "2026-12-21T12:00:00+00:00", "tokens": {"input": 1200, "output": 320, "total": 1520},
             "cost_usd": "0.000372", "failed": False,
             "limits": {"limit_requests": "500", "remaining_requests": "497", "reset_requests": "1s",
                        "limit_tokens": "200000", "remaining_tokens": "193000", "reset_tokens": "2s"}},
    "timezone": "UTC", "storage_ok": True, "warning_usd": "0.025", "warning": True,
}


def demo_usage(scenario):
    data = deepcopy(DEMO_USAGE)
    if scenario in ("missing", "empty"):
        for period in ("day", "month"):
            data[period] = dict(requests=1 if scenario == "missing" else 0,
                                input=0, output=0, total=0, unknown_usage=1 if scenario == "missing" else 0,
                                unpriced=1 if scenario == "missing" else 0, cost_usd="0")
        data["last"] = (dict(at="2026-12-21T12:00:00+00:00", tokens=None, cost_usd=None,
                             limits={}, failed=True) if scenario == "missing" else None)
        data["warning"] = False
    return data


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
            "usage": demo_usage(request.args.get("usage")),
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
