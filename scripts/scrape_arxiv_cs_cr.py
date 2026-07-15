"""Build a cybersecurity corpus from recent arXiv cs.CR submissions.

TR:
Bu dosya projenin veri toplama adimidir. Akademik kaynak olarak arXiv'in
resmi Atom API'sini kullanir ve `cs.CR` (Cryptography and Security) kategorisinde
en yeni yayinlanan makalelerin baslik ve ozetlerini ceker.

EN:
This file is the data collection step for assignment 1. It uses arXiv's
official Atom API and downloads titles and abstracts from the newest papers in
the `cs.CR` (Cryptography and Security) category.

The script uses arXiv's official Atom API and stores:
- raw paper metadata as JSON
- a clean text corpus made from titles and abstracts

Run from this folder:
    python3 scripts/scrape_arxiv_cs_cr.py
"""

from __future__ import annotations

import json
import re
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"

# TR: 100 makale yeterli buyuklukte ve hizli islenebilir bir corpus verir.
# EN: 100 papers create a corpus large enough for homework while keeping it fast.
MAX_RESULTS = 100

# TR: arXiv'in resmi API endpoint'i. HTML sayfa kazimak yerine bunu kullanmak daha stabil.
# EN: Official arXiv API endpoint. This is more stable than scraping HTML pages.
API_URL = "https://export.arxiv.org/api/query"

# TR: `cat:cs.CR`, arXiv'de Cryptography and Security kategorisini ifade eder.
# EN: `cat:cs.CR` means the Cryptography and Security category on arXiv.
SEARCH_QUERY = "cat:cs.CR"


def normalize_space(text: str) -> str:
    """Collapse repeated whitespace into a single clean space.

    TR:
    arXiv XML'inde baslik ve ozetler satir sonlari / fazla bosluklar icerebilir.
    BPE corpus'unda gereksiz bosluk gürültüsü olmasin diye bunlari sadelestiriyoruz.

    EN:
    arXiv XML titles and abstracts may contain line breaks or repeated spaces.
    We normalize them so the BPE corpus has cleaner text.
    """
    return re.sub(r"\s+", " ", text).strip()


def fetch_arxiv_feed() -> bytes:
    """Download the recent cs.CR Atom feed from arXiv.

    TR:
    Sorgu parametreleri burada hazirlaniyor:
    - `search_query`: hangi kategori aranacak
    - `start`: kacinci kayittan baslanacak
    - `max_results`: kac makale alinacak
    - `sortBy/submittedDate`: en yeni gonderiler once gelsin

    EN:
    Query parameters are prepared here:
    - `search_query`: which category to search
    - `start`: first result index
    - `max_results`: number of papers to fetch
    - `sortBy/submittedDate`: newest submissions first
    """
    params = {
        "search_query": SEARCH_QUERY,
        "start": 0,
        "max_results": MAX_RESULTS,
        "sortBy": "submittedDate",
        "sortOrder": "descending",
    }
    url = f"{API_URL}?{urllib.parse.urlencode(params)}"

    # TR: User-Agent eklemek API kullaniminda iyi pratiktir; istegin egitim amacli
    # oldugunu belli eder.
    # EN: Adding a User-Agent is good API practice; it identifies this as an
    # educational corpus builder.
    request = urllib.request.Request(
        url,
        headers={
            "User-Agent": "magibu-bpe-homework/1.0 (educational corpus builder)"
        },
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        return response.read()


def parse_feed(xml_bytes: bytes) -> list[dict[str, object]]:
    """Parse arXiv Atom XML into a list of plain Python dictionaries.

    TR:
    arXiv API XML/Atom formatinda doner. BPE egitimi icin XML'e ihtiyacimiz yok;
    baslik, ozet, yazar, kategori ve tarih gibi alanlari JSON'a uygun sade
    sozluklere donusturuyoruz.

    EN:
    The arXiv API returns XML/Atom. For BPE training we do not need XML; we
    convert useful fields such as title, abstract, authors, categories, and
    dates into simple JSON-friendly dictionaries.
    """
    # TR: Atom XML alan adlari namespace ile gelir; dogru tag'leri bulmak icin
    # bu namespace kisaltmalarini kullaniriz.
    # EN: Atom XML uses namespaces; these aliases let ElementTree find tags
    # correctly.
    ns = {
        "atom": "http://www.w3.org/2005/Atom",
        "arxiv": "http://arxiv.org/schemas/atom",
    }
    root = ET.fromstring(xml_bytes)
    papers: list[dict[str, object]] = []

    for entry in root.findall("atom:entry", ns):
        # TR: Her `entry` bir makaleyi temsil eder. Baslik ve ozet, tokenizer
        # corpus'unun ana metin kaynaklaridir.
        # EN: Each `entry` represents one paper. Title and abstract are the main
        # text sources for the tokenizer corpus.
        title = normalize_space(entry.findtext("atom:title", default="", namespaces=ns))
        abstract = normalize_space(entry.findtext("atom:summary", default="", namespaces=ns))
        published = normalize_space(entry.findtext("atom:published", default="", namespaces=ns))
        updated = normalize_space(entry.findtext("atom:updated", default="", namespaces=ns))
        arxiv_id = normalize_space(entry.findtext("atom:id", default="", namespaces=ns))

        authors = [
            normalize_space(author.findtext("atom:name", default="", namespaces=ns))
            for author in entry.findall("atom:author", ns)
        ]

        categories = [
            category.attrib.get("term", "")
            for category in entry.findall("atom:category", ns)
            if category.attrib.get("term")
        ]

        papers.append(
            {
                "id": arxiv_id,
                "title": title,
                "abstract": abstract,
                "authors": authors,
                "categories": categories,
                "published": published,
                "updated": updated,
            }
        )

    return papers


def build_corpus(papers: list[dict[str, object]]) -> str:
    """Create the final plain-text corpus from paper titles and abstracts.

    TR:
    Corpus'u duz metin olarak sakliyoruz cunku BPE algoritmasi sadece metindeki
    karakter/token tekrarlarini gormeli. Metadata ayri JSON dosyasinda tutulur.

    EN:
    The corpus is stored as plain text because BPE only needs the repeated
    character/token patterns. Metadata is kept separately in JSON.
    """
    chunks: list[str] = []
    for paper in papers:
        title = str(paper["title"])
        abstract = str(paper["abstract"])
        if not title or not abstract:
            continue
        chunks.append(f"Title: {title}\nAbstract: {abstract}")
    return "\n\n".join(chunks) + "\n"


def main() -> None:
    """Run the full scraping pipeline and write corpus files to disk.

    TR:
    Bu fonksiyon:
    1. klasorleri olusturur,
    2. arXiv'den XML verisini indirir,
    3. XML'i Python verisine cevirir,
    4. temiz corpus metnini olusturur,
    5. ham metadata ve corpus dosyalarini kaydeder.

    EN:
    This function:
    1. creates folders,
    2. downloads XML data from arXiv,
    3. parses XML into Python data,
    4. builds the clean corpus text,
    5. saves raw metadata and the corpus file.
    """
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    xml_bytes = fetch_arxiv_feed()
    papers = parse_feed(xml_bytes)
    corpus = build_corpus(papers)

    # TR: Metadata dosyasi, corpus'un hangi tarihte ve hangi sorgu ile
    # olusturuldugunu teslimde gostermek icin faydalidir.
    # EN: The metadata file is useful in the submission because it documents
    # when and how the corpus was created.
    metadata = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source": API_URL,
        "search_query": SEARCH_QUERY,
        "sort": "submittedDate descending",
        "max_results": MAX_RESULTS,
        "paper_count": len(papers),
        "papers": papers,
    }

    (RAW_DIR / "arxiv_cs_cr_recent.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (PROCESSED_DIR / "cybersecurity_corpus.txt").write_text(corpus, encoding="utf-8")

    print(f"papers: {len(papers)}")
    print(f"corpus characters: {len(corpus):,}")
    print(f"raw metadata: {RAW_DIR / 'arxiv_cs_cr_recent.json'}")
    print(f"corpus: {PROCESSED_DIR / 'cybersecurity_corpus.txt'}")


if __name__ == "__main__":
    main()
