
import re
import faiss
import numpy as np

from functools import lru_cache
from collections import Counter
from sentence_transformers import SentenceTransformer
from google import genai


# ==========================================
# LOAD EMBEDDING MODEL ONLY ONCE
# ==========================================

@lru_cache(maxsize=1)
def load_embedding_model():

    return SentenceTransformer(
        "sentence-transformers/all-MiniLM-L6-v2"
    )


# ==========================================
# TEXT PROCESSING
# ==========================================

def tokenize(text):

    return re.findall(
        r"[a-zA-Z0-9_]+",
        text.lower()
    )


# ==========================================
# DOCUMENT SEARCH ENGINE
# ==========================================

class DocumentSearch:

    def __init__(self):

        self.model = load_embedding_model()

        self.index = None
        self.chunks = []
        self.chunk_tokens = []
        self.document_frequencies = Counter()
        self.average_length = 0

    # --------------------------------------
    # BUILD SEARCH INDEX
    # --------------------------------------

    def build_index(self, chunks):

        if not chunks:
            raise ValueError("No document chunks provided.")

        self.chunks = chunks

        self.chunk_tokens = [
            tokenize(chunk) for chunk in chunks
        ]

        total_length = 0

        for tokens in self.chunk_tokens:

            total_length += len(tokens)

            for word in set(tokens):
                self.document_frequencies[word] += 1

        self.average_length = (
            total_length / len(self.chunk_tokens)
            if self.chunk_tokens else 0
        )

        embeddings = self.model.encode(
            chunks,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=True
        )

        embeddings = np.asarray(
            embeddings,
            dtype="float32"
        )

        self.embeddings = embeddings

        self.index = faiss.IndexFlatIP(
            embeddings.shape[1]
        )

        self.index.add(embeddings)

    # --------------------------------------
    # KEYWORD SEARCH (BM25)
    # --------------------------------------

    def keyword_search(self, question):

        query_tokens = tokenize(question)

        total_documents = len(self.chunks)

        scores = []

        k1 = 1.5
        b = 0.75

        for tokens in self.chunk_tokens:

            term_counts = Counter(tokens)

            document_length = len(tokens)

            score = 0

            for word in query_tokens:

                frequency = term_counts[word]

                if frequency == 0:
                    continue

                document_frequency = (
                    self.document_frequencies[word]
                )

                idf = np.log(
                    1 + (
                        total_documents - document_frequency + 0.5
                    ) / (document_frequency + 0.5)
                )

                denominator = frequency + k1 * (
                    1 - b + b * (
                        document_length /
                        max(self.average_length, 1)
                    )
                )

                score += idf * (
                    frequency * (k1 + 1) /
                    denominator
                )

            scores.append(score)

        return np.asarray(scores, dtype="float32")

    # --------------------------------------
    # HYBRID SEARCH
    # --------------------------------------

    def search(self, question, top_k=4):

        if self.index is None:
            raise ValueError(
                "Build the document index first."
            )

        if not question.strip():
            return []

        query_embedding = self.model.encode(
            [question],
            convert_to_numpy=True,
            normalize_embeddings=True
        )

        query_embedding = np.asarray(
            query_embedding,
            dtype="float32"
        )

        # Semantic similarity
        semantic_scores = (
            self.embeddings @ query_embedding[0]
        )

        # Keyword relevance
        keyword_scores = self.keyword_search(question)

        # Normalize keyword scores
        max_keyword = keyword_scores.max()

        if max_keyword > 0:
            keyword_scores = (
                keyword_scores / max_keyword
            )

        # Combine semantic and keyword scores
        combined_scores = (
            0.65 * semantic_scores +
            0.35 * keyword_scores
        )

        # Sort by combined relevance
        ranked_indices = np.argsort(
            combined_scores
        )[::-1]

        # Select relevant and diverse chunks
        selected = []

        max_results = min(
            top_k,
            len(self.chunks)
        )

        for candidate in ranked_indices:

            if len(selected) >= max_results:
                break

            candidate = int(candidate)

            if not selected:
                selected.append(candidate)
                continue

            # Avoid selecting nearly identical chunks
            similarity = (
                self.embeddings[selected] @
                self.embeddings[candidate]
            )

            maximum_similarity = float(
                similarity.max()
            )

            if maximum_similarity < 0.92:
                selected.append(candidate)

        # Fill remaining slots if necessary
        if len(selected) < max_results:

            for candidate in ranked_indices:

                candidate = int(candidate)

                if candidate not in selected:
                    selected.append(candidate)

                if len(selected) >= max_results:
                    break

        results = []

        for index in selected:

            results.append({
                "text": self.chunks[index],
                "score": float(combined_scores[index])
            })

        return results


# ==========================================
# GEMINI AI ANSWER GENERATION
# ==========================================

def generate_answer(api_key, question, search_results):

    if not search_results:
        return (
            "I couldn't find relevant information "
            "in the uploaded documents."
        )

    client = genai.Client(
        api_key=api_key
    )

    context = "\n\n".join(
        [
            f"Source {i + 1}:\n{result['text']}"
            for i, result in enumerate(search_results)
        ]
    )

    prompt = f"""
You are DocuMind AI, an intelligent document assistant.

Answer the user's question using ONLY the
provided document context.

IMPORTANT RULES:

1. Use information that is actually present
   in the retrieved document passages.

2. Do not invent facts or classifications.

3. If the document contains only a brief
   mention of a topic, explain that the
   information is incomplete.

4. Do not claim that the entire document
   lacks information based only on these
   retrieved passages.

5. If OCR text appears corrupted or incomplete,
   mention that limitation.

6. Give clear, structured answers.

DOCUMENT CONTEXT:

{context}

USER QUESTION:

{question}

Provide an accurate answer based on the sources.
"""

    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt
    )

    if not response.text:
        return (
            "Gemini could not generate an answer. "
            "Please try again."
        )

    return response.text
