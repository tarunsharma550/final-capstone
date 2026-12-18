from healthrag.chunking import chunk_document
from healthrag.extraction import extract


def run(text):
    return extract(chunk_document("d", text))


def test_extracts_each_relation_type():
    ex = run("## X\nAlpha interacts with Beta. Alpha is contraindicated in Renal Impairment. "
             "Alpha inhibits CYP1A1. Beta requires Prior Authorization Rule PA-9. "
             "Beta is covered under Formulary Tier Policy FT-1.")
    got = {(t.head, t.relation, t.tail) for t in ex.triples}
    assert got == {
        ("alpha", "INTERACTS_WITH", "beta"),
        ("alpha", "CONTRAINDICATED_IN", "renal impairment"),
        ("alpha", "INHIBITS", "cyp1a1"),
        ("beta", "REQUIRES_POLICY", "prior authorization rule pa-9"),
        ("beta", "COVERED_BY", "formulary tier policy ft-1"),
    }


def test_triples_carry_provenance():
    ex = run("## X\nAlpha interacts with Beta.")
    assert ex.triples[0].provenance == "d#0"


def test_brand_and_generic_resolve_to_one_node_even_if_alias_comes_later():
    ex = run("## X\nZorvex interacts with Lumarin.\n## Y\nZorvex is the brand name of zorvexamide.")
    assert ex.triples[0].head == "zorvexamide"
    assert ex.lexicon["zorvex"] == ex.lexicon["zorvexamide"] == "zorvexamide"


def test_condition_and_icd_code_resolve_to_one_node():
    ex = run("## X\nRenal Impairment is coded as ICD-10 N18.\nAlpha is contraindicated in Renal Impairment.")
    assert ex.triples[0].tail == "icd10:n18"
    assert ex.lexicon["n18"] == "icd10:n18"


def test_unmatched_sentences_ignored():
    assert run("## X\nClinical staff should follow local protocol.").triples == []
