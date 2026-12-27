from step1_fetch import edgar_fetcher as edgar


def test_company_name_maps_to_main_ticker():
    assert edgar.extract_ticker_from_text("What was Sanofi's revenue?") == "SNY"


def test_foreign_company_uses_20f(monkeypatch):
    recent = {
        "form": ["6-K", "20-F"],
        "filingDate": ["2026-03-01", "2026-02-17"],
        "accessionNumber": ["0000000000-26-000002", "0000000000-26-000001"],
        "primaryDocument": ["news.htm", "annual.htm"],
    }

    class Response:
        def json(self):
            return {"filings": {"recent": recent}}

    monkeypatch.setattr(edgar.requests, "get", lambda *args, **kwargs: Response())
    filing = edgar.get_latest_annual_filing("SNY")
    assert filing["form"] == "20-F"
    assert filing["url"].endswith("/annual.htm")
