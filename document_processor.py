
import fitz
import docx
import pptx
import pandas as pd
import pytesseract
import io
import os
import shutil

from PIL import Image


# ==========================================
# TESSERACT CONFIGURATION
# ==========================================

def configure_tesseract():
    """Find the Tesseract OCR installation."""

    tesseract_path = shutil.which("tesseract")

    if not tesseract_path:
        default_path = (
            r"C:\Program Files\Tesseract-OCR\tesseract.exe"
        )

        if os.path.exists(default_path):
            tesseract_path = default_path

    if not tesseract_path:
        raise RuntimeError(
            "Tesseract OCR was not found. "
            "Please check its installation."
        )

    pytesseract.pytesseract.tesseract_cmd = tesseract_path


# ==========================================
# PDF TEXT EXTRACTION WITH OCR
# ==========================================

def extract_pdf_text(file_bytes):
    """Extract selectable text and use OCR for scanned pages."""

    configure_tesseract()

    document = fitz.open(
        stream=file_bytes,
        filetype="pdf"
    )

    extracted_text = ""

    for page_number, page in enumerate(document, start=1):

        page_text = page.get_text().strip()

        # Use OCR when the page contains little selectable text.
        if len(page_text) < 80:

            try:
                pixmap = page.get_pixmap(
                    matrix=fitz.Matrix(2, 2),
                    alpha=False
                )

                image_bytes = pixmap.tobytes("png")

                image = Image.open(
                    io.BytesIO(image_bytes)
                )

                ocr_text = pytesseract.image_to_string(
                    image,
                    lang="eng"
                ).strip()

                if ocr_text:
                    page_text = ocr_text

            except Exception as error:
                print(
                    f"OCR failed on page {page_number}: {error}"
                )

        if page_text:
            extracted_text += (
                f"\n[Page {page_number}]\n"
                f"{page_text}\n"
            )

    document.close()

    return extracted_text


# ==========================================
# MULTI-FORMAT DOCUMENT EXTRACTION
# ==========================================

def extract_text_from_file(uploaded_file):
    """Extract text from PDF, DOCX, TXT, CSV and PPTX."""

    file_name = uploaded_file.name
    extension = os.path.splitext(file_name)[1].lower()

    file_bytes = uploaded_file.getvalue()

    extracted_text = ""

    # PDF
    if extension == ".pdf":

        extracted_text = extract_pdf_text(file_bytes)

    # DOCX
    elif extension == ".docx":

        document = docx.Document(
            io.BytesIO(file_bytes)
        )

        for paragraph in document.paragraphs:

            if paragraph.text.strip():
                extracted_text += paragraph.text + "\n"

        for table in document.tables:

            for row in table.rows:

                extracted_text += " | ".join(
                    cell.text for cell in row.cells
                ) + "\n"

    # TXT
    elif extension == ".txt":

        extracted_text = file_bytes.decode(
            "utf-8-sig",
            errors="replace"
        )

    # CSV
    elif extension == ".csv":

        dataframe = pd.read_csv(
            io.BytesIO(file_bytes)
        )

        extracted_text = dataframe.to_string(
            index=False
        )

    # PPTX
    elif extension == ".pptx":

        presentation = pptx.Presentation(
            io.BytesIO(file_bytes)
        )

        for slide_number, slide in enumerate(
            presentation.slides,
            start=1
        ):

            extracted_text += (
                f"\n[Slide {slide_number}]\n"
            )

            for shape in slide.shapes:

                if shape.has_text_frame:

                    extracted_text += (
                        shape.text + "\n"
                    )

                if shape.has_table:

                    for row in shape.table.rows:

                        extracted_text += " | ".join(
                            cell.text for cell in row.cells
                        ) + "\n"

    else:

        raise ValueError(
            f"Unsupported file format: {extension}"
        )

    if not extracted_text.strip():

        raise ValueError(
            f"No readable text found in {file_name}."
        )

    return extracted_text


# ==========================================
# TEXT CHUNKING
# ==========================================

def split_text_into_chunks(
    text,
    chunk_size=1000,
    overlap=200
):
    """Split extracted text into overlapping chunks."""

    if chunk_size <= 0 or overlap < 0:
        raise ValueError("Invalid chunk settings.")

    if overlap >= chunk_size:
        raise ValueError(
            "Overlap must be smaller than chunk size."
        )

    chunks = []
    start = 0

    while start < len(text):

        end = start + chunk_size

        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        start += chunk_size - overlap

    return chunks
