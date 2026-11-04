"""
Quick verification for SupplyScope's document loader.

Run from the SupplyScope project root:
    python test_document_loader.py

This test checks that the loader imports correctly, finds supported files,
and returns the expected fields. It does not call Gemini or any paid API.
"""

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    from Dataset.Document_Intelligence.document_loader import SupplyScopeDocumentLoader
except Exception as exc:
    print("FAIL: Could not import the document loader.")
    print(f"Details: {exc}")
    print(
        "\nCheck that document_loader.py is at "
        "Dataset/Document_Intelligence/document_loader.py"
    )
    raise SystemExit(1)


def main() -> int:
    loader = SupplyScopeDocumentLoader()
    folder = loader.documents_dir

    print("SUPPLYSCOPE DOCUMENT LOADER CHECK")
    print(f"Project documents folder: {folder}")

    if not folder.exists():
        print("FAIL: Documents/uploaded folder does not exist.")
        print("Create it and put your demo files inside.")
        return 1

    try:
        documents = loader.load_all()
    except Exception as exc:
        print("FAIL: Could not load documents.")
        print(f"Details: {exc}")
        return 1

    print(f"Supported documents found: {len(documents)}")
    if not documents:
        print("FAIL: No supported .txt, .docx, .pdf, or .xlsx files were found.")
        print("Extract the demo ZIP into Documents/uploaded, then run this again.")
        return 1

    failed = False
    for document in documents:
        required_keys = {"source", "path", "file_type", "text", "character_count", "empty"}
        missing = required_keys - set(document)
        if missing:
            failed = True
            print(f"FAIL: {document.get('source', 'Unknown file')} missing fields: {sorted(missing)}")
        elif document["empty"]:
            failed = True
            print(f"WARNING: {document['source']} produced no extracted text.")
        else:
            print(
                f"PASS: {document['source']} | type={document['file_type']} | "
                f"characters={document['character_count']}"
            )

    if failed:
        print("\nCHECK FINISHED WITH WARNINGS/FAILURES. Review the messages above.")
        return 1

    print("\nPASS: Loader imported and all discovered documents produced text.")
    print("This verifies extraction only. Document search and AI answers are the next stage.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
