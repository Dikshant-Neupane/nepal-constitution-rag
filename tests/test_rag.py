import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.rag import HybridIndex, answer, chunk_document  # noqa: E402

TEXT = """
1. Constitution as Fundamental Law: (1) This Constitution is the fundamental law of
Nepal. Any law inconsistent with this Constitution shall, to the extent of such
inconsistency, be void and of no effect whatsoever in the country.

7. Official Language: (1) The Nepali language in the Devnagari script shall be the
official language of Nepal for all official purposes of the government of Nepal.
"""


def make_index():
    return HybridIndex(chunk_document(TEXT, "sample"))


def test_retrieves_relevant_chunk():
    hits = make_index().search("official language of Nepal")
    assert hits and "official language" in hits[0][0].text.lower()


def test_answer_cites_evidence():
    result = answer(make_index(), "What is the fundamental law?")
    assert not result["refused"]
    assert result["citations"]


def test_abstains_on_unanswerable():
    result = answer(make_index(), "petrol price Kathmandu today")
    assert result["refused"]


def test_article_question_is_answered():
    text = TEXT + """
10. Not to Deprive of Citizenship: (1) No citizen of Nepal shall be deprived
of the right to obtain citizenship under this Constitution of Nepal.
"""
    index = HybridIndex(chunk_document(text, "sample"))
    result = answer(index, "What does Article 10 say about the right to citizenship?")
    assert not result["refused"]
    assert "citizenship" in result["answer"].lower()
