
from src.analytics.eda import generate_eda_report


def test_eda_report_generation():
    report = generate_eda_report()

    assert report is not None
    assert report.exists()
    assert report.is_file()
    assert report.stat().st_size > 0

    content = report.read_text(encoding="utf-8")

    assert content.strip()
