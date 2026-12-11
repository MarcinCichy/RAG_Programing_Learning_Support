"""Console interface using the same prepared data as Flask."""
from ai_service import answer_question


def run_console_interface():
    while True:
        question = input("Zadaj pytanie (lub wpisz 'exit'): ")
        if question.lower() == "exit":
            break
        print("\nOdpowiedź:", answer_question(question).answer)


if __name__ == "__main__":
    run_console_interface()
