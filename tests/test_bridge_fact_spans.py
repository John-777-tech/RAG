from types import SimpleNamespace

import tiktoken

from rag_base.bridge_coverage import HEADING, query_facets
from rag_base.bridge_fact_spans import FactSpanConfig, repair_fact_spans


CONFIG = FactSpanConfig()


def repair(query, blocks):
    encoding = tiktoken.get_encoding("cl100k_base")
    candidates = SimpleNamespace(ids=list(range(len(blocks))), blocks=blocks, relevance=[0.4] * len(blocks))
    initial = HEADING + blocks[0]
    return repair_fact_spans(query, query_facets(query, 6), candidates,
                             ([0], initial, len(encoding.encode(initial))), encoding, 2800, CONFIG,
                             [""] * len(blocks))


def test_comparison_fills_both_quarters_using_a_verbatim_measurement_span():
    query = ("What was North Harbor's equipment rental revenue as a percentage of total rental revenue "
             "for each quarter of 1H23?")
    q1 = "[C0]\nIn Q1 2023 North Harbor earned a total of $80 million in rental revenue, including $20 million in equipment rental revenue."
    q2 = ("[C1]\nThe announcement described a new office. In Q2 2023 North Harbor earned a total of "
          "$90 million in rental revenue, including $30 million in equipment rental revenue.")
    wrong = ("[C2]\nIn Q2 2024 North Harbor earned a total of $100 million in rental revenue, "
             "including $45 million in equipment rental revenue.")
    (selected, context, tokens), report = repair(query, [q1, q2, wrong])

    assert selected == [0, 1]
    assert report["fact_covered_before"] == 1 and report["fact_covered_after"] == 2
    span = report["fact_spans"][0]
    assert q2.partition("\n")[2][span["start"]:span["end"]] in context
    assert "$45 million" not in context and tokens <= 2800


def test_comparison_stays_unchanged_when_the_other_period_is_missing():
    query = "What percentage of Lake County households used public broadband in each quarter of 1H23?"
    q1 = "[C0]\nIn Q1 2023, 49% of Lake County households used public broadband."
    wrong = "[C1]\nIn Q2 2022, 68% of Lake County households used public broadband."
    (selected, context, _), report = repair(query, [q1, wrong])

    assert selected == [0] and context == HEADING + q1
    assert report["fact_covered_before"] == report["fact_covered_after"] == 1
    assert report["fact_requirements"] == 2


def test_already_grounded_statistical_question_keeps_its_original_context():
    query = ("In 2022, what percentage of residents who bought an electric bicycle used it for commuting?")
    correct = "[C0]\nIn 2022, 30% of residents who bought an electric bicycle used it for commuting."
    related = "[C1]\nIn 2024, 70% of residents said they would consider an electric bicycle for commuting."
    (selected, context, _), report = repair(query, [correct, related])

    assert selected == [0] and context == HEADING + correct
    assert report["fact_covered_before"] == report["fact_covered_after"] == 1


def test_nested_rate_keeps_both_denominators_in_one_verbatim_span():
    query = "In 2022, what percentage of residents commuted who bought an electric bicycle?"
    source = ("[C0]\nThe survey also measured car use. In 2022, 35% of residents bought an electric bicycle, "
              "with 40% of them commuting on the bicycle.")
    unrelated = "[C1]\nIn 2024, 80% of residents bought a non-electric bicycle."
    (selected, context, _), report = repair(query, [source, unrelated])

    assert selected == [0]
    assert "35%" in context and "40%" in context and "80%" not in context
    span = report["compacted_span"]
    original = source.partition("\n")[2]
    assert context.endswith(original[span["start"]:span["end"]])
