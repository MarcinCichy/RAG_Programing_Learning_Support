"""Run on the target architecture before enabling AI; no PDF/model/API needed."""
import argparse
from index_store import index_dir, load_index


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--index-dir", default=str(index_dir()))
    args = parser.parse_args()
    try:
        documents, index = load_index(args.index_dir)
    except Exception as error:
        parser.exit(1, f"Indeks nie przeszedł kontroli ({type(error).__name__}).\n")
    print(f"FAISS OK: {len(documents)} dokumentów, wymiar {index.d}; test odczytu i wyszukiwania OK.")


if __name__ == "__main__":
    main()
