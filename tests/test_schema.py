import pytest
from pydantic import ValidationError
from app.schemas import QuestionRequest


def test_empty_question_rejected():
    with pytest.raises(ValidationError):
        QuestionRequest(question="")


def test_question_too_long_rejected():
    with pytest.raises(ValidationError):
        QuestionRequest(question="a" * 2001)


def test_valid_question_ok():
    q = QuestionRequest(question="德塔森特的核心产品体系是什么？")
    assert q.question