from typing import List


class RecursiveCharacterTextSplitter:
    """
    Minimal reimplementation of langchain's RecursiveCharacterTextSplitter,
    used to avoid pulling in the full langchain_text_splitters package
    (which eagerly imports spacy, broken on this Python version).
    """

    def __init__(self, chunk_size: int, chunk_overlap: int, length_function=len,
                 separators: List[str] = None):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.length_function = length_function
        self.separators = separators or ["\n\n", "\n", " ", ""]

    def split_text(self, text: str) -> List[str]:
        return self._split(text, self.separators)

    def _split(self, text: str, separators: List[str]) -> List[str]:
        if not text:
            return []

        separator = separators[-1]
        remaining_separators = []
        for i, sep in enumerate(separators):
            if sep == "" or sep in text:
                separator = sep
                remaining_separators = separators[i + 1:]
                break

        splits = text.split(separator) if separator else list(text)
        splits = [s for s in splits if s]

        good_splits: List[str] = []
        chunks: List[str] = []

        for s in splits:
            if self.length_function(s) < self.chunk_size:
                good_splits.append(s)
            else:
                if good_splits:
                    chunks.extend(self._merge(good_splits, separator))
                    good_splits = []
                if remaining_separators:
                    chunks.extend(self._split(s, remaining_separators))
                else:
                    chunks.append(s)

        if good_splits:
            chunks.extend(self._merge(good_splits, separator))

        return chunks

    def _merge(self, splits: List[str], separator: str) -> List[str]:
        chunks: List[str] = []
        current: List[str] = []
        current_len = 0

        for s in splits:
            s_len = self.length_function(s)
            sep_len = self.length_function(separator) if current else 0

            if current_len + sep_len + s_len > self.chunk_size and current:
                chunks.append(separator.join(current))

                while current_len > self.chunk_overlap and len(current) > 1:
                    removed = current.pop(0)
                    current_len -= self.length_function(removed) + self.length_function(separator)

            current.append(s)
            current_len += s_len + (self.length_function(separator) if len(current) > 1 else 0)

        if current:
            chunks.append(separator.join(current))

        return chunks
