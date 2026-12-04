from pathlib import Path

from bs4 import BeautifulSoup

from ingest import extract_metadata, is_text_div, parse_html


def write_html(tmp_path: Path, name: str, body: str) -> Path:
    path = tmp_path / name
    path.write_text(f"<html><body>{body}</body></html>", encoding="utf-8")
    return path


def test_div_paragraphs_are_extracted(tmp_path):
    # Regression test: Apple's 10-K has no <p> tags; its narrative lives in <div>s,
    # which the original parser skipped (8 eval questions had no evidence in the index).
    path = write_html(tmp_path, "Apple_10-K_2025.html",
                      "<div><span>The Company had approximately 166,000 employees.</span></div>")
    doc = parse_html(path)
    assert "166,000 employees" in doc["full_text"]


def test_nested_divs_are_not_duplicated(tmp_path):
    path = write_html(tmp_path, "Apple_10-K_2025.html",
                      "<div><div>Inner paragraph.</div><div>Second paragraph.</div></div>")
    doc = parse_html(path)
    assert doc["full_text"].count("Inner paragraph.") == 1
    assert doc["full_text"].count("Second paragraph.") == 1


def test_divs_inside_tables_are_captured_once(tmp_path):
    path = write_html(tmp_path, "Apple_10-K_2025.html",
                      "<table><tr><td><div>iPhone</div></td><td><div>209,586</div></td></tr></table>")
    doc = parse_html(path)
    assert doc["full_text"].count("209,586") == 1
    assert [b["type"] for b in doc["content"]] == ["table"]


def test_hidden_xbrl_header_is_dropped(tmp_path):
    path = write_html(tmp_path, "Microsoft_10-K_2025.html",
                      '<div style="display:none"><ix:header>FY false 0000789019</ix:header></div>'
                      "<p>Real text.</p>")
    doc = parse_html(path)
    assert "0000789019" not in doc["full_text"]
    assert "Real text." in doc["full_text"]


def test_is_text_div():
    soup = BeautifulSoup("<div id='outer'><div id='leaf'>text</div><p>x</p></div>", "html.parser")
    assert is_text_div(soup.find(id="leaf"))
    assert not is_text_div(soup.find(id="outer"))


def test_metadata_from_filename():
    meta = extract_metadata(Path("Microsoft_ETC_Q4_2025.html"), [], "")
    assert (meta["ticker"], meta["company"], meta["document_type"], meta["fiscal_period"]) == \
           ("MSFT", "Microsoft", "ETC", "Q4_2025")
    assert meta["document_id"] == "msft_etc_Q4_2025_Microsoft_ETC_Q4_2025"


def test_unknown_filename_falls_back_to_unknown():
    meta = extract_metadata(Path("Amazon_10-Q_2025.html"), [], "")
    assert meta["ticker"] == "UNKNOWN"
    assert meta["company"] == "UNKNOWN"
