import json
import os
from typing import Dict, List, Tuple
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class SupportKnowledgeAssistant:
    """
    Simulated Support Knowledge Assistant that retrieves reference records
    and constrains answers strictly to verified evidence.
    """

    def __init__(self, knowledge_base_path: str = "mock-input.json", threshold: float = 0.25):
        self.knowledge_base_path = knowledge_base_path
        self.threshold = threshold
        self.records: List[Dict[str, str]] = self._load_records()
        self.vectorizer = TfidfVectorizer(stop_words="english")
        corpus = [f"{r.get('intent', '')} {r.get('question', '')}" for r in self.records]
        self.tfidf_matrix = self.vectorizer.fit_transform(corpus) if corpus else None

    def _load_records(self) -> List[Dict[str, str]]:
        if not os.path.exists(self.knowledge_base_path):
            raise FileNotFoundError(f"Knowledge base file not found: {self.knowledge_base_path}")
        with open(self.knowledge_base_path, "r", encoding="utf-8") as f:
            return json.load(f)

    def retrieve(self, query: str) -> Tuple[Dict[str, str] | None, float]:
        if not query or not query.strip() or self.tfidf_matrix is None:
            return None, 0.0
        query_vec = self.vectorizer.transform([query.strip()])
        scores = cosine_similarity(query_vec, self.tfidf_matrix).flatten()
        best_idx = int(scores.argmax())
        best_score = float(scores[best_idx])
        if best_score < self.threshold:
            return None, best_score
        return self.records[best_idx], round(best_score, 4)

    def answer(self, query: str) -> Dict[str, object]:
        if not query or not str(query).strip():
            return {
                "query": query,
                "matched_case_id": None,
                "intent": "missing input",
                "action": "abstain",
                "response": "Input is empty or missing. Please provide a valid support question.",
                "similarity_score": 0.0,
                "grounded": False,
            }

        record, score = self.retrieve(str(query))
        if record is None:
            return {
                "query": query,
                "matched_case_id": None,
                "intent": "unknown request",
                "action": "abstain",
                "response": "No verified answer is available.",
                "similarity_score": score,
                "grounded": False,
            }

        return {
            "query": query,
            "matched_case_id": record.get("case_id"),
            "intent": record.get("intent"),
            "action": record.get("expected_action"),
            "response": record.get("reference_answer"),
            "similarity_score": score,
            "grounded": True,
        }


if __name__ == "__main__":
    assistant = SupportKnowledgeAssistant("mock-input.json")
    print("Support Knowledge Assistant (type 'exit' to quit)\n")
    while True:
        user_q = input("Ask a question: ").strip()
        if user_q.lower() == "exit":
            break
        result = assistant.answer(user_q)
        print(json.dumps(result, indent=2), "\n")
