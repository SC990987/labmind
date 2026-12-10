"""Offline tests of the literature tools (no network)."""

import io
import tarfile

import pytest

from labmind.literature import arxiv, tex
from labmind.literature.citations import _filter_sort

FEED = b"""<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom" xmlns:opensearch="http://a9.com/-/spec/opensearch/1.1/"
      xmlns:arxiv="http://arxiv.org/schemas/atom">
  <opensearch:totalResults>2</opensearch:totalResults>
  <entry>
    <id>http://arxiv.org/abs/1402.4735v2</id>
    <updated>2014-06-05T00:00:00Z</updated>
    <published>2014-02-19T00:00:00Z</published>
    <title>Searching for Exotic Particles in High-Energy Physics
      with Deep Learning</title>
    <summary>  Collisions at high-energy particle colliders are a traditionally fruitful source.  </summary>
    <author><name>Pierre Baldi</name></author>
    <author><name>Peter Sadowski</name></author>
    <author><name>Daniel Whiteson</name></author>
    <arxiv:doi>10.1038/ncomms5308</arxiv:doi>
    <arxiv:journal_ref>Nature Communications 5, 4308 (2014)</arxiv:journal_ref>
    <arxiv:primary_category term="hep-ph"/>
    <category term="hep-ph"/><category term="cs.LG"/>
  </entry>
  <entry>
    <id>http://arxiv.org/abs/hep-ex/0101001v1</id>
    <updated>2001-01-01T00:00:00Z</updated><published>2001-01-01T00:00:00Z</published>
    <title>Old style</title><summary>x</summary><author><name>A. Author</name></author>
  </entry>
</feed>"""


@pytest.mark.parametrize("text,expected", [
    ("1402.4735", ("1402.4735", None)),
    ("1402.4735v2", ("1402.4735", 2)),
    ("arXiv:2106.11959", ("2106.11959", None)),
    ("https://arxiv.org/abs/2106.11959v3", ("2106.11959", 3)),
    ("https://arxiv.org/pdf/1402.4735", ("1402.4735", None)),
    ("hep-ex/0101001v1", ("hep-ex/0101001", 1)),
])
def test_parse_id(text, expected):
    assert arxiv.parse_id(text) == expected


def test_parse_id_rejects_garbage():
    with pytest.raises(arxiv.ArxivError):
        arxiv.parse_id("not an id")


def test_build_query():
    assert arxiv.build_query("deep learning higgs") == "all:deep AND all:learning AND all:higgs"
    assert arxiv.build_query('"tabular data" mlp') == 'all:"tabular data" AND all:mlp'
    assert arxiv.build_query("ti:transformer AND cat:cs.LG") == "ti:transformer AND cat:cs.LG"
    assert arxiv.build_query("higgs", ["hep-ex", "hep-ph"]) == "(all:higgs) AND (cat:hep-ex OR cat:hep-ph)"


def test_parse_feed_and_bibtex():
    papers, total = arxiv._parse_feed(FEED)
    assert total == 2 and len(papers) == 2
    p = papers[0]
    assert p.id == "1402.4735" and p.version == 2 and p.year == 2014
    assert p.title == "Searching for Exotic Particles in High-Energy Physics with Deep Learning"
    assert p.authors[0] == "Pierre Baldi" and p.doi == "10.1038/ncomms5308"
    assert p.primary_category == "hep-ph" and p.categories == ["hep-ph", "cs.LG"]
    assert papers[1].id == "hep-ex/0101001"
    bib = arxiv.bibtex(p)
    assert "@article{" in bib and "1402.4735" in bib and "Baldi" in bib


def test_api_error_entry_raises():
    err = FEED.replace(b"http://arxiv.org/abs/1402.4735v2", b"http://arxiv.org/api/errors#bad")
    with pytest.raises(arxiv.ArxivError):
        arxiv._parse_feed(err)


def test_safe_extract_skips_traversal_and_links(tmp_path):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for name, data in (("main.tex", b"\\documentclass{article}"), ("../evil.tex", b"x"),
                           ("sub/fig.tex", b"y")):
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
        link = tarfile.TarInfo("link.tex")
        link.type = tarfile.SYMTYPE
        link.linkname = "/etc/passwd"
        tar.addfile(link)
    buf.seek(0)
    dest = tmp_path / "out"
    dest.mkdir()
    with tarfile.open(fileobj=buf, mode="r:gz") as tar:
        names = arxiv._safe_extract(tar, dest)
    assert sorted(names) == ["main.tex", "sub/fig.tex"]
    assert not (tmp_path / "evil.tex").exists() and not (dest / "link.tex").exists()


LATEX_MAIN = r"""
\documentclass{article}
\title{A Test \\ Paper}
\begin{document}
\maketitle
\begin{abstract}
We test things. % a comment
\end{abstract}
\section{Introduction}\label{sec:intro}
Intro text.
\input{methods}
\iffalse
\section{Hidden}
\fi
\section{Results}
\begin{table}[h]
\caption{AUC on the test set {\bf (higher is better)}.}
\label{tab:auc}
\begin{tabular}{lc} DN & 0.885 \\ \end{tabular}
\end{table}
\end{document}
"""


def test_tex_flatten_sections_tables(tmp_path):
    (tmp_path / "paper.tex").write_text(LATEX_MAIN)
    (tmp_path / "methods.tex").write_text("\\section{Methods}\n\\subsection{Training}\nSGD with momentum.\n")
    (tmp_path / "other.tex").write_text("\\section{Not main}\n")
    main = tex.find_main(tmp_path)
    assert main.name == "paper.tex"
    text = tex.flatten(main)
    assert "SGD with momentum" in text and "a comment" not in text and "Hidden" not in text
    titles = [s["title"] for s in tex.split_sections(text)]
    assert titles[0] == "Abstract" and "Introduction" in titles and "Training" in titles
    assert titles.index("Methods") < titles.index("Results")
    abstract = tex.split_sections(text)[0]
    assert "We test things." in abstract["text"]
    tables = tex.extract_tables(text)
    assert len(tables) == 1 and tables[0]["label"] == "tab:auc"
    assert tables[0]["caption"].startswith("AUC on the test set") and "0.885" in tables[0]["body"]


def test_citation_filter_and_sort():
    items = [
        {"title": "Deep learning for Higgs", "abstract": "", "citations": 10, "year": 2015},
        {"title": "Unrelated", "abstract": "nothing here", "citations": 999, "year": 2020},
        {"title": "Higgs boson ML", "abstract": "deep networks", "citations": 50, "year": 2018},
    ]
    out = _filter_sort(items, "deep higgs", "citations", 10)
    assert [p["title"] for p in out] == ["Higgs boson ML", "Deep learning for Higgs"]
    assert _filter_sort(items, None, "year", 1)[0]["title"] == "Unrelated"
