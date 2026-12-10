from typing import List, Dict
import time
from pinecone import Pinecone
from config import Config

class PineconeUploader:
    """
    Uploads chunks to a Pinecone index configured with integrated embedding
    (index has an `embed` model attached, e.g. llama-text-embed-v2), so raw
    text is sent and Pinecone generates the vectors server-side.
    """

    def __init__(self):
        self.pc = Pinecone(api_key=Config.PINECONE_API_KEY)
        self.index_name = Config.PINECONE_INDEX_NAME
        self.namespace = Config.PINECONE_NAMESPACE

        print(f"Connecting to Pinecone index: {self.index_name}")
        self.index = self.pc.Index(host=Config.PINECONE_HOST)
        print("Successfully connected to Pinecone!")
        self._check_index_status()

    def _check_index_status(self):
        try:
            stats = self.index.describe_index_stats()
            print(f"Vector Count: {stats.get('total_vector_count', 0)}")
            print(f"Dimension: {stats.get('dimension', 'Unknown')}")
        except Exception as e:
            print(f"Error checking index status: {e}")

    def upload_chunks(self, chunks: List[Dict], batch_size: int = 96):
        """
        Upload chunks as records; Pinecone embeds the `text` field automatically.
        """
        if not chunks:
            print("No chunks to upload")
            return

        records = []
        for chunk in chunks:
            metadata = chunk.get("metadata", {})
            record = {
                "_id": chunk["id"],
                "text": chunk["text"],
                **metadata,
            }
            records.append(record)

        total_uploaded = 0
        for i in range(0, len(records), batch_size):
            batch = records[i:i + batch_size]
            batch_num = i // batch_size + 1

            for attempt in range(6):
                try:
                    self.index.upsert_records(self.namespace, batch)
                    total_uploaded += len(batch)
                    print(f"Uploaded batch {batch_num}: {len(batch)} records")
                    break
                except Exception as e:
                    if "RESOURCE_EXHAUSTED" in str(e) or "429" in str(e):
                        wait = 15 * (attempt + 1)
                        print(f"Rate limited on batch {batch_num}, waiting {wait}s...")
                        time.sleep(wait)
                    else:
                        print(f"Error uploading batch {batch_num}: {e}")
                        break
            else:
                print(f"Giving up on batch {batch_num} after repeated rate limiting")

            time.sleep(1.5)

        print(f"\nTotal records uploaded: {total_uploaded}")
        print(f"Updated index stats: {self.index.describe_index_stats()}")

    def delete_all_vectors(self):
        try:
            self.index.delete(delete_all=True, namespace=self.namespace)
            print("All vectors deleted")
        except Exception as e:
            print(f"Error deleting vectors: {e}")

    def get_index_stats(self):
        return self.index.describe_index_stats()

if __name__ == "__main__":
    uploader = PineconeUploader()
    print(f"Index Stats: {uploader.get_index_stats()}")
