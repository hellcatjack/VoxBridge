import pytest

from voxbridge.cli.demo_streaming_ws import _reading_sentence_end, _reading_text
from voxbridge.streaming.reading_flow import reading_placement


@pytest.mark.parametrize("text,expected", [
    ("This clause continues,", False),
    ("This sentence is complete.", True),
    ("Does the sentence end?", True),
    ("We work in the U.S.", False),
    ("We work in the U.S. together.", True),
    ("本句继续展开，", False),
    ("这是一句完整的话。", True),
    ("次の部分に続きます、", False),
    ("ここで文が終わります。", True),
])
def test_reading_end_reuses_backend_boundaries_without_word_lists(text, expected):
    assert _reading_sentence_end(text) is expected


@pytest.mark.parametrize("source,expected", [
    ("We work in the U.S. together. Then we return.", "We work in the U.S. together.\nThen we return."),
    ("The value is 3.14. It is correct.", "The value is 3.14.\nIt is correct."),
    ("这一句话没有结束，后面的子句继续。下一句话开始。", "这一句话没有结束，后面的子句继续。\n下一句话开始。"),
    ("この文は続きます、ここで終わります。次の文です。", "この文は続きます、ここで終わります。\n次の文です。"),
    ("\"The sentence ends.\" The next sentence starts.", "\"The sentence ends.\"\nThe next sentence starts."),
])
def test_reading_text_only_changes_visual_whitespace(source, expected):
    assert _reading_text(source) == expected
    assert "".join(_reading_text(source).split()) == "".join(source.split())


def test_stable_clauses_share_a_paragraph_until_the_sentence_ends():
    previous = None
    placements = []
    for sid, ends in (("s1", False), ("s2", False), ("s3", True), ("s4", True)):
        previous = reading_placement(
            sentence_id=sid, previous=previous, sentence_end=ends,
            source_separator="", translation_separator=" ",
        )
        placements.append(previous)
    assert [item["paragraph_id"] for item in placements] == ["s1", "s1", "s1", "s4"]
    assert placements[0]["source_separator"] == ""
    assert placements[0]["translation_separator"] == " "
