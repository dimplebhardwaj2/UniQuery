import argparse
import csv
import json
from pathlib import Path

import ollama

from config import EMBEDDING_MODEL, MODEL_NAME
from data_handler import ingest_pdf
from llm_services import NO_ANSWER, generate_answer, get_embedding_model, get_llm, get_retriever
from vector_db_manager import create_vector_db

FIXTURES = Path(__file__).with_name("evaluation")


def normalize(text):
    return " ".join(text.casefold().split())


def support_retrieved(case, chunks):
    return all(
        any(
            chunk.metadata["source"] == passage["source"]
            and chunk.metadata["page"] == passage["page"]
            and normalize(passage["text"]) in normalize(chunk.page_content)
            for chunk in chunks
        )
        for passage in case["support"]
    )


def answer_for_evaluation(question, chunks, llm, baseline=False):
    try:
        return generate_answer(question, chunks, llm, baseline=baseline), ""
    except ollama.ResponseError as exc:
        return "", str(exc)


def evaluate(pdf, questions, output):
    cases = json.loads(questions.read_text(encoding="utf-8-sig"))
    database = create_vector_db(ingest_pdf(pdf), get_embedding_model())
    try:
        llm = get_llm()
        retriever = get_retriever(database, llm)

        output.parent.mkdir(parents=True, exist_ok=True)
        fields = [
            "id", "chat_model", "embedding_model", "question", "reference_answer",
            "expected_support", "retrieved_chunks",
            "support_retrieved", "original_answer", "updated_answer",
            "original_phrase_check", "updated_phrase_check",
            "original_error", "updated_error",
        ]
        with output.open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=fields)
            writer.writeheader()
            for case in cases:
                question = case["question"]
                chunks = retriever.invoke(question)
                original, original_error = answer_for_evaluation(question, chunks, llm, baseline=True)
                updated, updated_error = answer_for_evaluation(question, chunks, llm)
                phrases = case["answer_phrases"]
                writer.writerow({
                    "id": case["id"],
                    "chat_model": MODEL_NAME,
                    "embedding_model": EMBEDDING_MODEL,
                    "question": question,
                    "reference_answer": case["reference_answer"],
                    "expected_support": json.dumps(case["support"]),
                    "retrieved_chunks": json.dumps([
                        {**chunk.metadata, "text": chunk.page_content} for chunk in chunks
                    ]),
                    "support_retrieved": support_retrieved(case, chunks) if case["support"] else "",
                    "original_answer": original,
                    "updated_answer": updated,
                    "original_error": original_error,
                    "updated_error": updated_error,
                    "original_phrase_check": (
                        all(normalize(phrase) in normalize(original) for phrase in phrases)
                        if phrases else ""
                    ),
                    "updated_phrase_check": (
                        all(normalize(phrase) in normalize(updated) for phrase in phrases)
                        if phrases else updated.strip() == NO_ANSWER
                    ),
                })
                file.flush()
                print(f"Completed {case['id']}")
    finally:
        database.delete_collection()


def main():
    parser = argparse.ArgumentParser(description="Compare both answer prompts on shared retrieval results.")
    parser.add_argument("--pdf", type=Path, default=FIXTURES / "sample-admissions.pdf")
    parser.add_argument("--questions", type=Path, default=FIXTURES / "questions.json")
    parser.add_argument("--output", type=Path, default=FIXTURES / "results.csv")
    args = parser.parse_args()
    for model in (MODEL_NAME, EMBEDDING_MODEL):
        try:
            ollama.show(model)
        except Exception as exc:
            parser.exit(1, f"Ollama could not load {model}. Start Ollama and run 'ollama pull {model}'.\n{exc}\n")
    evaluate(args.pdf, args.questions, args.output)
    print(f"Saved results to {args.output}")


if __name__ == "__main__":
    main()
