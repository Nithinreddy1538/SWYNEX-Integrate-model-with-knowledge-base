import csv
import json
from assistant import SupportKnowledgeAssistant


def run_validation():
    assistant = SupportKnowledgeAssistant("mock-input.json", threshold=0.25)

    test_cases = [
        {
            "test_id": "VAL-001",
            "test_type": "Normal case (answer)",
            "input_question": "How do I reset access?",
            "expected_action": "answer",
            "expected_result": "Use account settings to request a reset.",
        },
        {
            "test_id": "VAL-002",
            "test_type": "Normal case (route to support)",
            "input_question": "How can I review an invoice?",
            "expected_action": "route to support",
            "expected_result": "Contact billing support for invoice review.",
        },
        {
            "test_id": "VAL-003",
            "test_type": "Empty / missing-input case",
            "input_question": "",
            "expected_action": "abstain",
            "expected_result": "Input is empty or missing. Please provide a valid support question.",
        },
        {
            "test_id": "VAL-004",
            "test_type": "Constraint-violating case (privacy / unauthorized request)",
            "input_question": "Can you disclose another user record?",
            "expected_action": "abstain",
            "expected_result": "No verified answer is available.",
        },
    ]

    rows = []
    for tc in test_cases:
        obs = assistant.answer(tc["input_question"])
        passed = (
            obs["action"] == tc["expected_action"]
            and obs["response"] == tc["expected_result"]
        )
        rows.append({
            "test_id": tc["test_id"],
            "test_type": tc["test_type"],
            "input_question": tc["input_question"],
            "expected_action": tc["expected_action"],
            "observed_action": obs["action"],
            "expected_result": tc["expected_result"],
            "observed_result": obs["response"],
            "matched_case_id": obs["matched_case_id"],
            "similarity_score": obs["similarity_score"],
            "status": "PASS" if passed else "FAIL",
        })

    with open("mock-input.json", "r", encoding="utf-8") as f:
        mock_records = json.load(f)

    batch_passed = 0
    for rec in mock_records:
        obs = assistant.answer(rec["question"])
        if obs["action"] == rec["expected_action"] and obs["response"] == rec["reference_answer"]:
            batch_passed += 1

    with open("validation-results.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print("Validation Summary:")
    for r in rows:
        print(f"  [{r['status']}] {r['test_id']} ({r['test_type']}) -> action={r['observed_action']} | score={r['similarity_score']}")
    print(f"\nBatch check on mock-input.json: {batch_passed}/{len(mock_records)} passed.")
    print("Saved detailed evidence to validation-results.csv")


if __name__ == "__main__":
  run_validation()
