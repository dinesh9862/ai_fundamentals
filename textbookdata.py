import re
from pypdf import PdfReader

# Configuration
PDF_PATH = "C:\\Users\\Dinesh N\\Downloads\\Maths_text_book.pdf"
OUTPUT_PATH = "input.txt"

def clean_extracted_text(text):
    """Cleans extracted PDF text to prevent garbage data in training."""
    
    # 1. Remove standalone page numbers (e.g., numbers sitting alone on a line)
    text = re.sub(r'^\s*\d+\s*$', '', text, flags=re.MULTILINE)
    
    # 2. Fix words split across lines by hyphens (e.g., "linear alge-\nbra" -> "linear algebra")
    text = re.sub(r'(\w+)-\n(\w+)', r'\1\2', text)
    
    # 3. Replace single newlines within sentences with spaces (preserves real paragraph breaks)
    # A single newline not preceded by punctuation is usually just PDF text wrapping
    text = re.sub(r'(?<![\.\?\!\:\n])\n(?![A-Z\n])', ' ', text)
    
    # 4. Collapse multiple consecutive blank lines into a single blank line
    text = re.sub(r'\n\s*\n', '\n\n', text)
    
    # 5. Remove non-standard unicode garbage characters (keep standard ASCII + math symbols)
    text = re.sub(r'[^\x00-\x7F\u0370-\u03FF\u2200-\u22FF]+', ' ', text)
    
    # 6. Normalize multiple spaces to a single space
    text = re.sub(r'[ \t]+', ' ', text)
    
    return text.strip()

def process_pdf():
    print(f"Reading PDF: {PDF_PATH}...")
    reader = PdfReader(PDF_PATH)
    total_pages = len(reader.pages)
    print(f"Total pages found: {total_pages}")
    
    full_text = []
    
    for i, page in enumerate(reader.pages):
        page_text = page.extract_text()
        if page_text:
            full_text.append(page_text)
        if (i + 1) % 50 == 0:
            print(f"Processed {i + 1}/{total_pages} pages...")
            
    raw_text = "\n".join(full_text)
    print("Cleaning extracted text...")
    cleaned_text = clean_extracted_text(raw_text)
    
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        f.write(cleaned_text)
        
    print(f"Done! Saved cleaned dataset to '{OUTPUT_PATH}'")
    print(f"Final character count: {len(cleaned_text):,}")

if __name__ == "__main__":
    process_pdf()