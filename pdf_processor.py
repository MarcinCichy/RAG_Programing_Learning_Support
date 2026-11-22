def extract_text_from_pdf(pdf_path, start_page, end_page):
    """Page numbers are one-based, inclusive; parser imported only for preparation."""
    from PyPDF2 import PdfReader
    with open(pdf_path, "rb") as file:
        reader = PdfReader(file)
        if not 1 <= start_page <= end_page <= len(reader.pages):
            raise ValueError("Nieprawidłowy zakres stron PDF")
        return "\n\n".join(reader.pages[i].extract_text() or ""
                           for i in range(start_page - 1, end_page))
