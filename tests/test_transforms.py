from fairdetect import transforms
from fairdetect.data import sample_persuade

TEXT = "Dear Editor, I don't agree! Their well-known plan costs $3.50; it's too much.\nThanks."


def test_lowercase():
    assert transforms.lowercase("Hello, World.") == "hello, world."


def test_strip_punctuation_keeps_word_internal_marks():
    out = transforms.strip_punctuation(TEXT)
    assert out == "Dear Editor I don't agree Their well-known plan costs 3.50 it's too much Thanks"


def test_dictation_is_lowercase_single_stream():
    out = transforms.dictation(TEXT)
    assert out == out.lower()
    assert "\n" not in out and "  " not in out
    assert not any(c in out for c in ",!;$")
    assert out.split()[:4] == ["dear", "editor", "i", "don't"]


def test_dictation_preserves_word_count_and_is_idempotent():
    plain = "One two. Three, four five!"
    assert len(transforms.dictation(plain).split()) == len(plain.split())
    assert transforms.dictation(transforms.dictation(TEXT)) == transforms.dictation(TEXT)


def test_homophones_rate_bounds():
    text = "Their dog went to the park and then it's gone."
    assert transforms.homophones(text, rate=0.0) == text
    assert transforms.homophones(text, rate=1.0) == "There dog went too the park and than its gone."


def test_homophones_only_touch_listed_words():
    text = "Their dog went to the park."
    out = transforms.apply("homophones", text, seed=1)
    for before, after in zip(text.split(), out.split()):
        assert before == after or before.strip(".").lower() in transforms.HOMOPHONES


def test_apply_is_deterministic_and_covers_every_transform():
    for name in transforms.TRANSFORMS:
        assert transforms.apply(name, TEXT, seed=5) == transforms.apply(name, TEXT, seed=5)
        assert transforms.apply(name, "", seed=5) == ""
    assert set(transforms.TRANSFORMS) == {"lowercase", "no_punctuation", "dictation", "homophones"}


def test_persuade_sample_is_prompt_matched_disjoint_and_seeded():
    essays = [{"id": f"{p}{ell}{i}", "prompt": p, "ell": ell}
              for p, n_ell, n_native in (("A", 5, 40), ("B", 6, 7), ("C", 0, 9))
              for ell, n in (("Yes", n_ell), ("No", n_native)) for i in range(n)]
    essays.append({"id": "unknown", "prompt": "A", "ell": ""})
    split = sample_persuade(essays, seed=1)
    assert split == sample_persuade(list(reversed(essays)), seed=1)
    assert "unknown" not in split

    def count(prompt, name):
        return sum(1 for k, v in split.items() if k.startswith(prompt) and v == name)

    assert count("A", "persuade_ell") == count("A", "persuade_native_test") == 5
    assert count("A", "persuade_native_calib") == 5
    # prompt B has only 7 non-ELL essays: 3 test + 3 calibration, all 6 ELL kept
    assert (count("B", "persuade_ell"), count("B", "persuade_native_test"),
            count("B", "persuade_native_calib")) == (6, 3, 3)
    assert count("C", "persuade_native_test") == 0


def test_persuade_sample_fraction_keeps_matching():
    essays = [{"id": f"{ell}{i}", "prompt": "A", "ell": ell}
              for ell, n in (("Yes", 10), ("No", 50)) for i in range(n)]
    sets = list(sample_persuade(essays, seed=1, fraction=0.5).values())
    assert [sets.count(s) for s in ("persuade_ell", "persuade_native_test",
                                    "persuade_native_calib")] == [5, 5, 5]
