
import re
import pdfplumber


def extract_pdf_text(uploaded_file):
    """
    Extract text from an uploaded PDF resume.
    Accepts a Streamlit UploadedFile object.
    """
    text = []

    try:
        with pdfplumber.open(uploaded_file) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text()
                if page_text:
                    text.append(page_text)

    except Exception as e:
        raise ValueError(f"Unable to read PDF: {e}")

    extracted_text = "\n".join(text)

    if not extracted_text.strip():
        raise ValueError(
            "No readable text found. The PDF may be scanned or image-based."
        )

    return extracted_text


def clean_text(text):
    """
    Normalize resume or job description text.
    Preserve technical keywords and programming languages.
    """
    if not isinstance(text, str):
        text = str(text)

    text = text.lower()

    # Normalize common technical terms
    text = re.sub(r"\bc\s*\+\s*\+", "cpp", text)
    text = re.sub(r"\bc\s*#", "csharp", text)
    text = re.sub(r"\.net\b", "dotnet", text)
    text = re.sub(r"\bnode\.js\b", "nodejs", text)

    # Remove URLs and email addresses
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"\S+@\S+", " ", text)

    # Keep letters, digits, and useful technical symbols
    text = re.sub(r"[^a-z0-9+#./\s-]", " ", text)

    # Normalize whitespace
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def process_resume_text(text):
    """Process extracted resume text."""
    if not text or not text.strip():
        raise ValueError("Resume text is empty.")

    return clean_text(text)


def process_job_description(text):
    """Process job description text."""
    if not text or not text.strip():
        raise ValueError("Job description is empty.")

    return clean_text(text)
