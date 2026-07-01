from pathlib import Path
from app.utils import safe_paper_id

def test_safe_paper_id():
    assert safe_paper_id(Path("My-Paper Folder")) == "my_paper_folder"
