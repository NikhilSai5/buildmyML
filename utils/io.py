# utils/io.py

import os

UPLOAD_DIR = "uploaded_files"
os.makedirs(UPLOAD_DIR, exist_ok=True)

def save_upload_file(upload_file, filename: str) -> str:
    """Save uploaded file to disk and return the file path."""
    file_path = os.path.join(UPLOAD_DIR, filename)

    with open(file_path, "wb") as f:
        f.write(upload_file.read())

    return file_path
