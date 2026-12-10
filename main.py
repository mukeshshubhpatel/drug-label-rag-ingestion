from config import Config
from pdf_processor import PDFProcessor
from pinecone_uploader import PineconeUploader
from search_engine import SearchEngine

def main():
    # 1. Process PDFs
    print("="*50)
    print("Step 1: Processing PDFs")
    print("="*50)

    processor = PDFProcessor()
    chunks = processor.process_pdf_folder(Config.PDF_FOLDER)

    if not chunks:
        print("No chunks created. Exiting.")
        return

    # 2. Upload to Pinecone (index has integrated embedding, so raw text is uploaded)
    print("\n" + "="*50)
    print("Step 2: Uploading to Pinecone")
    print("="*50)

    uploader = PineconeUploader()
    uploader.upload_chunks(chunks)

    # 3. Test search
    print("\n" + "="*50)
    print("Step 3: Testing Search")
    print("="*50)

    search_engine = SearchEngine()

    # Interactive search
    while True:
        try:
            query = input("\nEnter your search query (or 'quit' to exit): ")
        except EOFError:
            break
        if query.lower() in ['quit', 'exit', 'q']:
            break

        results = search_engine.search(query, top_k=3)
        search_engine.print_results(results)

if __name__ == "__main__":
    main()