import pytest

from fairdetect.render import render

SUMMARY = {"detectors": {"x": {"gap": 0.1234, "gap_ci": [-0.01, 0.2], "n": 1330}}, "name": "abc"}


def test_formats():
    out = render("{{d.x.gap|pct}} {{d.x.gap|pp}} {{d.x.gap_ci|ppci}} {{ d.x.n | int }} {{name}}",
                 SUMMARY)
    assert out == "12.3% +12.3 pp [-1.0, +20.0] 1,330 abc"


def test_missing_key_fails_loudly():
    with pytest.raises(KeyError):
        render("{{d.x.nope|pct}}", SUMMARY)
