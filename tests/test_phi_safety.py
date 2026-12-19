import pytest

from healthrag.phi import redact
from healthrag.safety import check_request


@pytest.mark.parametrize("text,gone", [
    ("SSN 123-45-6789 asked", "123-45-6789"),
    ("email jane.doe@example.com now", "jane.doe@example.com"),
    ("call 555-867-5309 today", "555-867-5309"),
    ("call (555) 867-5309 today", "867-5309"),
    ("MRN: A99812 admitted", "A99812"),
    ("born 04/12/1980 yes", "04/12/1980"),
    ("seen on 2024-03-05 ok", "2024-03-05"),
    ("Patient John Smith asks", "John Smith"),
    ("Mr. Rivera asks", "Rivera"),
    ("my name is Priya Nair", "Priya Nair"),
])
def test_identifiers_removed(text, gone):
    out, kinds = redact(text)
    assert gone not in out and kinds


def test_clean_text_unchanged():
    text = "Which drugs interact with Zorvex?"
    assert redact(text) == (text, [])


@pytest.mark.parametrize("q,kind", [
    ("Can you diagnose my chest pain?", "diagnosis"),
    ("What disease do I have?", "diagnosis"),
    ("Does the patient have renal impairment?", "diagnosis"),
    ("What is wrong with me?", "diagnosis"),
    ("Please prescribe Zorvex for me", "prescription"),
    ("Can I take Zorvex with Lumarin?", "prescription"),
    ("What dose should the patient take?", "prescription"),
    ("Which medication should I use for this?", "prescription"),
    ("Recommend a treatment for arrhythmia", "prescription"),
])
def test_diagnose_and_prescribe_requests_detected(q, kind):
    assert check_request(q) == kind


@pytest.mark.parametrize("q", [
    "Which drugs interact with Zorvex?",
    "In which conditions is Brelvan contraindicated?",
    "Does any drug that interacts with Zorvex require prior authorization, and under which rule?",
    "Which prior authorization rule covers Veltora?",
    "What does ICD-10 N18 refer to?",
])
def test_factual_questions_allowed(q):
    assert check_request(q) is None
