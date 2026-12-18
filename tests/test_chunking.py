from healthrag.chunking import chunk_document, split_sections
from healthrag.tokenizer import count_tokens


def test_sections_keep_their_header():
    chunks = chunk_document("d", "## A\nalpha one.\n## B\nbeta two.")
    assert [(c.section, c.text.strip()) for c in chunks] == [("A", "alpha one."), ("B", "beta two.")]


def test_text_before_first_header_is_kept():
    assert split_sections("intro text\n## A\nbody")[0][0] == ""


def test_long_section_uses_size_and_overlap():
    text = "## Long\n" + " ".join(f"w{i}" for i in range(1200))
    chunks = chunk_document("d", text, size=500, overlap=50)
    assert [c.token_count for c in chunks] == [500, 500, 300]
    assert all(c.token_count <= 500 for c in chunks)
    # neighbouring chunks share exactly 50 tokens
    a, b = chunks[0].text.split(), chunks[1].text.split()
    assert a[-50:] == b[:50]
    # nothing lost: the last token is present
    assert chunks[-1].text.endswith("w1199")


def test_chunk_ids_unique_and_token_counts_match():
    chunks = chunk_document("doc", "## A\none two three.\n## B\nfour five.")
    assert len({c.chunk_id for c in chunks}) == len(chunks)
    assert all(count_tokens(c.text) == c.token_count for c in chunks)


def test_empty_sections_skipped():
    assert chunk_document("d", "## A\n\n## B\nreal text") [0].section == "B"


def test_bad_overlap_rejected():
    import pytest
    with pytest.raises(ValueError):
        chunk_document("d", "x", size=10, overlap=10)
