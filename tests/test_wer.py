from asr_bench.metrics.wer import align_counts, pooled, utterance_wer


def test_counts_hand_computed():
    assert align_counts("a b c d".split(), "a x c d e".split()) == (1, 0, 1)
    assert align_counts("a b c".split(), "a c".split()) == (0, 1, 0)
    assert align_counts([], ["x"]) == (0, 0, 1)


def test_numbers_normalized_before_scoring():
    assert utterance_wer("How much juice is in one lime?", "how much juice is in 1 lime").wer == 0.0


def test_best_alternative_reference():
    r = utterance_wer("the meeting is at noon", "the meeting is at 12 pm",
                      alternatives=["the meeting is at 12 pm"])
    assert r.wer == 0.0


def test_pooled_weights_by_reference_words():
    a = utterance_wer("the cat sat down", "the cat sat down")
    b = utterance_wer("hello", "goodbye")
    assert abs(pooled([a, b]) - 1 / 5) < 1e-9
