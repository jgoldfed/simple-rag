from typing import List, Dict
from pathlib import Path
from pypdf import PdfReader

class PdfLoader:
    def __init__(self, directory_path: str):
        self.directory_path = Path(directory_path)

    def load(self) -> List[Dict]:
        if not self.directory_path.is_dir():
            raise NotADirectoryError(f"The path {self.directory_path} is not a directory.")

        pdf_contents = []
        self._load_recursive(self.directory_path, pdf_contents)
        return pdf_contents

    def _load_recursive(self, current_path: Path, pdf_contents: List[Dict]):
        for item in current_path.iterdir():
            if item.is_file() and item.suffix.lower() == '.pdf':
                try:
                    # --- NEW: Capture Last Modified Time ---
                    mtime = item.stat().st_mtime
                    
                    reader = PdfReader(str(item))
                    text_content = []

                    for page in reader.pages:
                        extracted = page.extract_text()
                        if extracted:
                            text_content.append(extracted)

                    relative_path = item.relative_to(self.directory_path)
                    
                    pdf_contents.append({
                        "doc_name": str(relative_path),
                        "content": "\n".join(text_content),
                        "mtime": mtime  # <--- Pass timestamp to system
                    })
                except Exception as e:
                    print(f"Error processing {item}: {str(e)}")
            elif item.is_dir():
                self._load_recursive(item, pdf_contents)

if __name__ == "__main__":
    directory_path = input("Enter the path to your PDF directory: ")
    loader = PdfLoader(directory_path)
    all_pdf_contents = loader.load()
    print(f"Loaded {len(all_pdf_contents)} PDFs.")
    # Verify we caught the time
    if all_pdf_contents:
        print(f"Sample timestamp: {all_pdf_contents[0].get('mtime')}")