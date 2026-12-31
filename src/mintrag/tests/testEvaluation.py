import json

from mintrag.eval.fathoms import Fathoms
from mintrag.eval.evaluation import Evaluation
from mintrag.schemas import FathomsDataset, QuestionAnswersPair


def test_load_fathoms_dataset_preserves_nested_answers_and_sources(tmp_path) -> None:
    dataset_path = tmp_path / "fathoms.json"
    dataset_path.write_text(
        json.dumps(
            {
                "Text-Only": [
                    {
                        "question": "What are the two stages?",
                        "files": ["paper-one.pdf", "paper-two.pdf"],
                        "answers": [["rationale generation", "answer inference"]],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    evaluation = Evaluation(dataset_path, "", "")

    dataset = evaluation.loadFathomsDataset(dataset_path)

    assert dataset.pairs[0].answers == [["rationale generation", "answer inference"]]
    assert dataset.pairs[0].sources == ["paper-one.pdf", "paper-two.pdf"]


def test_fathoms_evaluate_scores_alternative_answers_and_writes_report(tmp_path) -> None:
    dataset = FathomsDataset(
        pairs=[
            QuestionAnswersPair(
                question="What are the stages?",
                answers=[["rationale generation", "answer inference"]],
                sources=["paper.pdf"],
            )
        ]
    )
    output = tmp_path / "report.json"

    report = Fathoms(
        dataset=dataset,
        generatedAnswers=[
            "The stages are rationale generation and answer inference."
        ],
        output=output,
    ).evaluate()

    assert report["score"] == 1.0
    assert report["correct"] == 1
    assert json.loads(output.read_text(encoding="utf-8"))["accuracy"] == 1.0


def test_fathoms_loads_generated_answers_from_notebook(tmp_path) -> None:
    notebook = tmp_path / "evaluation.ipynb"
    notebook.write_text(
        json.dumps(
            {
                "cells": [
                    {
                        "outputs": [
                            {
                                "text": [
                                    "[Answer(text='The answer is convolution.', "
                                    "sources=[]), Answer(text=\"A second answer\", "
                                    "sources=[]), Answer(text='It\\'s a third "
                                    "answer.', sources=[])]"
                                ]
                            }
                        ]
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    assert Fathoms.loadGeneratedAnswers(notebook) == [
        "The answer is convolution.",
        "A second answer",
        "It's a third answer.",
    ]
