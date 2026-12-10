from typing import List, Dict
from pinecone import Pinecone
from config import Config

class SearchEngine:
    """
    Queries a Pinecone index configured with integrated embedding.
    """

    def __init__(self):
        self.pc = Pinecone(api_key=Config.PINECONE_API_KEY)
        self.index = self.pc.Index(host=Config.PINECONE_HOST)
        self.namespace = Config.PINECONE_NAMESPACE

    def search(self, query: str, top_k: int = 3) -> List[Dict]:
        results = self.index.search(
            namespace=self.namespace,
            query={"inputs": {"text": query}, "top_k": top_k},
        )
        hits = results.get("result", {}).get("hits", [])
        return hits

    def print_results(self, results: List[Dict]):
        if not results:
            print("No results found.")
            return

        for i, hit in enumerate(results, 1):
            fields = hit.get("fields", {})
            print(f"\n[{i}] score={hit.get('_score'):.4f} source={fields.get('source')}")
            text = fields.get("text", "")
            print(text[:500] + ("..." if len(text) > 500 else ""))

if __name__ == "__main__":
    engine = SearchEngine()
    results = engine.search("What is the recommended dose of metformin?", top_k=3)
    engine.print_results(results)
