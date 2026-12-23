from datetime import UTC, datetime, timedelta
from email.utils import format_datetime


def test_retry_after():
    from adalat.ml import retry_after

    now = datetime.now(UTC).replace(microsecond=0)
    assert retry_after("20", now) == 20
    assert (
        retry_after(format_datetime(now + timedelta(seconds=7), usegmt=True), now) == 7
    )
    assert retry_after("invalid", now) == 0
