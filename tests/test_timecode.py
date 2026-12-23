import random

import pytest

from meetingai.timecode import format_range, format_timecode, parse_range, parse_timecode


def test_integer_truncation_and_roundtrip():
    rng = random.Random(8)
    values = [0, 1, 99, 59950, 59999, 60000, 3599999, 3600000, 3661999]
    values.extend(rng.randrange(10**10) for _ in range(5000))
    for ms in values:
        for precision, unit in [(0, 1000), (1, 100), (3, 1)]:
            formatted = format_timecode(ms, precision)
            assert ":60" not in formatted
            assert parse_timecode(formatted) == ms // unit * unit
        assert parse_range(format_range(ms, ms + 1)) == (ms, ms + 1)
    assert format_timecode(59999, 1) == "00:59.9"
    assert format_timecode(3661999, 3) == "1:01:01.999"
    assert parse_range("72.4-1:02:03.4") == (72400, 3723400)
    assert parse_range("01:12-01:15") == (72000, 75000)


@pytest.mark.parametrize("value", ["", "-1", "123:60", "1:62:00", "1:2:3:4", "9.9999", "nan"])
def test_invalid_timecode(value):
    with pytest.raises(ValueError):
        parse_timecode(value)


@pytest.mark.parametrize("value", ["4-2", "4-4", "4", "1-2-3"])
def test_invalid_range(value):
    with pytest.raises(ValueError):
        parse_range(value)
