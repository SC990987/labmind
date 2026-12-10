"""Citation integrity: paper cards checked against arXiv and the DOI registry (network mocked), BibTeX parsing,
and `lit verify --report` finding citations that match no card."""

import textwrap

import pytest

from labmind import api
from labmind.literature import arxiv, http
from labmind.literature import verify as vf
from labmind.memory.store import MemoryStore

PAPER = arxiv.Paper(id="1811.11718", version=1, title="Partial Convolution based Padding",
                    authors=["Guilin Liu", "Kevin J. Shih", "Ting-Chun Wang", "Fitsum A. Reda"],
                    summary="", published="2018-11-28T00:00:00Z", updated="2018-11-28T00:00:00Z",
                    doi="10.1000/example")
BIB = textwrap.dedent("""\
    ## Citation

    ```bibtex
    @article{Liu2018Partial,
      title = {Partial Convolution based {Padding}},
      author = {Liu, Guilin and Shih, Kevin J. and Wang, Ting-Chun and Reda, Fitsum A.},
      year = {2018},
      eprint = {1811.11718v1}
    }
    ```
    """)


@pytest.fixture
def store(project):
    return MemoryStore.for_project(project)


@pytest.fixture
def fake_arxiv(monkeypatch):
    def metadata(arxiv_id):
        if arxiv_id.startswith("1811.11718"):
            return PAPER
        raise arxiv.ArxivError(f"arXiv has no paper {arxiv_id}")
    monkeypatch.setattr(arxiv, "metadata", metadata)


def card(store, title=PAPER.title, authors=None, year=2018, body=BIB, doc_id="arxiv:1811.11718", **meta):
    authors = PAPER.authors if authors is None else authors
    return store.new("paper", title, {"authors": authors, "year": year, "version": "v1", "source_sha256": "x", **meta},
                     doc_id=doc_id, body=body)


def levels(res):
    return {c["check"]: c["level"] for c in res["checks"]}


def test_bibtex_fields():
    f = vf.bibtex_fields('@article{K,\n  title = {A {GPU} Study of {\\"U}ber},\n  author = "Doe, J. and Roe, R.",\n'
                         '  year = 2020,\n  note = {a, b}\n}')
    assert f["title"] == 'A GPU Study of \\"Uber' and f["author"] == "Doe, J. and Roe, R."
    assert f["year"] == "2020" and f["note"] == "a, b"
    assert vf._bib_first_surname("Doe, J. and Roe, R.") == "doe"
    assert vf._bib_first_surname("Jane Doe and R. Roe") == "doe"


def test_a_matching_card_is_verified(store, fake_arxiv):
    res = vf.verify_card(card(store), doi_source=None)
    assert res["verdict"] == "verified", res["checks"]
    assert levels(res) == {"title": "ok", "authors": "ok", "year": "ok", "bibtex": "ok"}


def test_cards_that_describe_another_paper_are_flagged(store, fake_arxiv):
    wrong = vf.verify_card(card(store, title="Attention Is All You Need", authors=["Ashish Vaswani"], year=2017),
                           doi_source=None)
    assert wrong["verdict"] == "fabricated or wrong"
    assert levels(wrong)["title"] == "error" and levels(wrong)["authors"] == "error" and levels(wrong)["year"] == "error"
    missing = vf.verify_card(card(store, doc_id="arxiv:2101.00001"), doi_source=None)
    assert missing["verdict"] == "fabricated or wrong" and levels(missing)["arxiv"] == "error"
    odd_year = vf.verify_card(card(store, doc_id="arxiv:1811.11718v1", year="twenty"), doi_source=None)
    assert levels(odd_year)["year"] == "error"


def test_partial_matches_ask_for_a_check(store, fake_arxiv):
    short = BIB.replace("Wang, Ting-Chun and Reda, Fitsum A.", "others")
    res = vf.verify_card(card(store, authors=PAPER.authors[:2], year=2019, body=short), doi_source=None)
    assert res["verdict"] == "check"
    assert levels(res) == {"title": "ok", "authors": "warning", "year": "warning", "bibtex": "warning"}
    unread = store.new("paper", PAPER.title, {"authors": PAPER.authors, "year": 2018}, doc_id="arxiv:1811.11718v2",
                       body=BIB)
    res = vf.verify_card(unread, doi_source=None)
    assert res["verdict"] == "check" and levels(res)["source"] == "warning"


def test_doi_checks(store, fake_arxiv, monkeypatch):
    calls = []

    def get_json(url, params=None, **kw):
        calls.append(url)
        if url.endswith("DOI:10.1000/example"):
            return {"title": "Partial convolution based padding"}
        raise http.HttpError("HTTP 404 Not Found", status=404)
    monkeypatch.setattr(http, "get_json", get_json)
    ok = vf.verify_card(card(store, doi="10.1000/example"))
    assert ok["verdict"] == "verified" and levels(ok)["doi"] == "ok"
    bad = vf.verify_card(card(store, doc_id="arxiv:1811.11718v3", doi="10.1000/nothing"))
    assert levels(bad)["doi"] == "error" and bad["verdict"] == "fabricated or wrong"

    def offline(url, params=None, **kw):
        raise http.HttpError("connection refused")
    monkeypatch.setattr(http, "get_json", offline)
    res = vf.verify_card(card(store, doc_id="arxiv:1811.11718v4", doi="10.1000/example"))
    assert levels(res)["doi"] == "unchecked" and res["verdict"] == "check"
    no_id = store.new("paper", "Some book", {"authors": ["A. Writer"], "year": 1990}, doc_id="book:writer1990")
    assert levels(vf.verify_card(no_id))["identifier"] == "error"


def test_set_card_bibtex_replaces_the_entry(store):
    c = card(store)
    vf.set_card_bibtex(c, "@article{New2018,\n  title = {T}\n}", "inspire")
    again = store.get(c.id)
    assert "@article{New2018," in again.body and "Liu2018Partial" not in again.body
    assert again.meta["bibtex_source"] == "inspire"
    bare = store.new("paper", "Bare", {"authors": ["A B"], "year": 2020}, doc_id="arxiv:2001.00001", body="## TL;DR\n")
    vf.set_card_bibtex(bare, "@misc{B2020,\n  title = {Bare}\n}", "arxiv")
    assert "## Citation\n\n```bibtex\n@misc{B2020," in store.get(bare.id).body


def test_lit_verify_report_lists_unresolved_citations(project, store, fake_arxiv):
    from labmind import writeup as wu

    card(store)
    issue = store.new("issue", "Edge AUC lags", {"severity": "high", "sources": ["arxiv:1811.11718"],
                                                 "evidence": ["E001"]})
    wu.writeup(project, issue.id, figures=False)
    readme = project.reports_dir / issue.path.stem / "README.md"
    text = readme.read_text().replace("## Summary\n", "## Summary\n\nAs shown [@Liu2018Partial; @Ghost2030].\n", 1)
    readme.write_text(text)
    res = api.lit_verify(report=issue.id, doi_source="none", project_dir=project.root)
    assert res["unresolved"] == ["[@Ghost2030]"] and not res["ok"]
    assert [p["id"] for p in res["papers"]] == ["arxiv:1811.11718"] and res["papers"][0]["verdict"] == "verified"
    res = api.lit_verify(["arxiv:9999.99999"], doi_source="none", project_dir=project.root)
    assert res["papers"][0]["verdict"] == "no card" and not res["ok"]
