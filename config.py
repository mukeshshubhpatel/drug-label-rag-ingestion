import os
from dotenv import load_dotenv

load_dotenv()

class Config:
    # Pinecone Configuration
    PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
    PINECONE_ENVIRONMENT = os.getenv("PINECONE_ENVIRONMENT")
    PINECONE_INDEX_NAME = os.getenv("PINECONE_INDEX_NAME", "pdf-embeddings")
    
    # THIS IS THE COMPLETE HOST URL - Use this
    PINECONE_HOST = os.getenv("PINECONE_HOST")
    
    # Or without https:// if needed
    PINECONE_HOST_NO_PROTOCOL = "drug-questionnaire-73g0cht.svc.aped-4627-b74a.pinecone.io"
    
    PINECONE_MODEL = "llama-text-embed-v2"
    VECTOR_DIMENSION = 1024  # For llama-text-embed-v2
    PINECONE_NAMESPACE = "drug-data"

    # Processing Configuration
    CHUNK_SIZE = 1000
    CHUNK_OVERLAP = 200

    # File Paths
    PDF_FOLDER = os.path.join(os.path.dirname(__file__), "Drug data")
    
    # Device configuration
    DEVICE = "cpu"  # or "cuda" if you have GPU