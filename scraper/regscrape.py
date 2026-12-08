#!/usr/bin/env python3
"""
regscrape.py - Collect RBI and SEBI regulatory documents (default 2006-2026)
and pack them into a corpus for building a QnA benchmark.

Subcommands
-----------
  rbi    Scrape RBI notifications / Master Directions / Master Circulars
         (enumerates NotificationUser.aspx?Id=N, which covers all three).
  sebi   Scrape SEBI circulars, master circulars and regulations via the
         Legal listing on sebi.gov.in, then each detail page + PDF.
  pack   Clean, filter by year, dedupe and write:
           corpus_full.jsonl.gz      - everything (keep for your RAG index)
           benchmark_sample.jsonl.gz - stratified sample to upload for QnA
           stats.json

Examples
--------
  python regscrape.py rbi  --out data --start-id 2500 --end-id 14000
  python regscrape.py sebi --out data --types circulars master_circulars regulations
  python regscrape.py sebi --out data --probe          # dump raw listing HTML to debug
  python regscrape.py pack --out data --from-year 2006 --to-year 2026 --sample 800

The scraper is resumable: re-running skips documents already saved.
Be polite: defaults are 3 workers with a delay; don't crank them up.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import random
import re
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime
from pathlib import Path
from urllib.parse import urljoin, parse_qs, urlparse

import requests
from bs4 import BeautifulSoup

try:
    from tqdm import tqdm
except ImportError:  # tqdm is optional
    def tqdm(it=None, **kw):
        return it

UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/124.0 Safari/537.36 (academic research crawler)")

MONTHS = {m: i for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], 1)}
DATE_RE = re.compile(
    r"\b(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)[a-z]*\.?\s+(\d{1,2})\s*,?\s*(\d{4})\b",
    re.I)
# RBI/2020-21/72 and RBI/FED/2015-16/1 (Master Directions carry a dept code)
RBI_REF_RE = re.compile(r"RBI\s?/\s?(?:[A-Z]+\s?/\s?)*\d{4}\s?-\s?\d{2,4}\s?/\s?\d+")
# Fallback: the department's own circular number, e.g. UBD.PCB.Cir.No.29/13.05.000/2005-06,
# DBOD.No.BP.BC.12/21.04.048/2006-07, FEMA.96/2003-RB, A.P. (DIR Series) Circular No. 25
RBI_DEPT_REF_RE = re.compile(
    r"\b(?:[A-Z]{2,6}\.[\w.()\s]{0,40}?(?:No|Cir)\.?\s?[\w.()]*\s?/\s?[\d.]+\s?/\s?\d{4}-\d{2,4}"
    r"|FEMA\s?\.?\s?\d+\s?\(?R?\)?/\d{4}-RB"
    r"|A\.\s?P\.\s?\(DIR Series\) Circular No\.\s?\d+)")
SEBI_REF_RE = re.compile(r"SEBI/[A-Z0-9_/.\-()]+?/\d{4}/\d+|SEBI/HO/[A-Z0-9_/.\-()]+?/\d+", re.I)


# --------------------------------------------------------------------------- utils
def make_session() -> requests.Session:
    s = requests.Session()
    s.headers.update({"User-Agent": UA, "Accept-Language": "en-US,en;q=0.9"})
    adapter = requests.adapters.HTTPAdapter(pool_connections=8, pool_maxsize=8)
    s.mount("https://", adapter)
    s.mount("http://", adapter)
    return s


def fetch(session, url, method="GET", data=None, retries=4, delay=0.6, timeout=40, binary=False,
          headers=None):
    """GET/POST with retry + backoff. Returns text/bytes or None."""
    for attempt in range(retries):
        try:
            time.sleep(delay * (1 + random.random() * 0.5))
            r = session.request(method, url, data=data, timeout=timeout, headers=headers)
            if r.status_code == 404:
                return None
            if r.status_code in (429, 500, 502, 503, 504):
                raise requests.HTTPError(f"HTTP {r.status_code}")
            r.raise_for_status()
            return r.content if binary else r.text
        except Exception as e:  # noqa: BLE001
            if attempt == retries - 1:
                print(f"  ! giving up on {url}: {e}", file=sys.stderr)
                return None
            time.sleep(2 ** attempt * 2)
    return None


def parse_date(text: str) -> str | None:
    m = DATE_RE.search(text or "")
    if not m:
        return None
    mon = MONTHS.get(m.group(1)[:3].lower())
    try:
        return date(int(m.group(3)), mon, int(m.group(2))).isoformat()
    except (TypeError, ValueError):
        return None


def clean_text(t: str) -> str:
    t = t.replace("\xa0", " ").replace("\r", "")
    t = re.sub(r"[ \t]+", " ", t)
    t = re.sub(r"\n\s*\n\s*\n+", "\n\n", t)
    return t.strip()


def html_to_text(node) -> str:
    for bad in node.select("script, style, noscript"):
        bad.decompose()
    return clean_text(node.get_text("\n"))


def pdf_to_text(pdf_bytes: bytes) -> str:
    """Extract text with PyMuPDF, falling back to pypdf."""
    try:
        import fitz  # PyMuPDF
        with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
            return clean_text("\n".join(p.get_text() for p in doc))
    except Exception:  # noqa: BLE001
        pass
    try:
        from pypdf import PdfReader
        reader = PdfReader(io.BytesIO(pdf_bytes))
        return clean_text("\n".join((p.extract_text() or "") for p in reader.pages))
    except Exception:  # noqa: BLE001
        return ""


def classify(title: str, default: str) -> str:
    t = (title or "").lower()
    if "master direction" in t or default == "master_direction":
        return "master_direction"
    if "master circular" in t:
        return "master_circular"
    if default in ("act", "rule", "guideline"):
        return default
    if "regulations" in t and "amendment" not in t and default == "regulation":
        return "regulation"
    # RBI's consolidated rulebooks: "Reserve Bank of India (...) Directions, 2025"
    if re.search(r"\)\s*directions?,\s*\d{4}", t) and "amendment" not in t:
        return "master_direction"
    # FEMA regulations notified by RBI: "Foreign Exchange Management (...) Regulations, 2000"
    if "foreign exchange management" in t and "regulations" in t:
        return "regulation"
    # G-Sec auction/tender notices and bid forms: not regulations, kept out of the QnA sample
    if default == "circular" and re.match(
            r"(tender for|auction (for|of)|goi notification|government of india notification|"
            r"scheme for non-competitive|underwriting auction|.*government stock.*auction)", t):
        return "market_notice"
    return default


def save_json(path: Path, obj: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


# --------------------------------------------------------------------------- RBI
RBI_BASE = "https://www.rbi.org.in/Scripts/NotificationUser.aspx?Id={id}&Mode=0"


def rbi_parse(html: str, nid: int, url: str) -> dict | None:
    soup = BeautifulSoup(html, "lxml")

    # Title: RBI puts it in a td.tableheader; fall back to <title>.
    title = ""
    for td in soup.select("td.tableheader, .tableheader"):
        txt = td.get_text(" ", strip=True)
        if re.fullmatch(r"\(?\s*[\d.]+\s*[kKmM][bB]\s*\)?", txt):  # PDF size label
            continue
        if len(txt) > 8 and not DATE_RE.fullmatch(txt):
            title = txt
            break
    if not title and soup.title:
        title = soup.title.get_text(" ", strip=True)
    title = re.sub(r"^Reserve Bank of India\s*-\s*Notifications?\s*", "", title).strip()

    # Content container
    content = (soup.select_one("table.tablebg") or soup.select_one("#doublescroll")
               or soup.select_one("div.content") or soup.body)
    if content is None:
        return None
    text = html_to_text(content)

    pdf_url = None
    for a in (content.find_all("a", href=True) or soup.find_all("a", href=True)):
        h = a["href"]
        if "rdocs" in h.lower() and h.lower().endswith(".pdf"):
            pdf_url = urljoin(url, h)
            break

    # Invalid / empty IDs render a shell page with no real body. Some documents (large
    # Master Directions) are PDF-only: keep those, the caller pulls the PDF text.
    if not title or title.lower() in ("reserve bank of india", "notifications"):
        return None
    if len(text) < 300 and not pdf_url:
        return None

    ref = RBI_REF_RE.search(text)
    return {
        "doc_id": f"RBI-{nid}",
        "regulator": "RBI",
        "doc_type": classify(title, "circular"),
        "title": title,
        # skip "Withdrawn with effect from <date>" banners when picking the issue date
        "date": (parse_date("\n".join(l for l in text[:1500].splitlines()
                                      if "withdrawn" not in l.lower()))
                 or parse_date(text)),
        "ref_no": ref.group(0) if ref else None,
        "url": url,
        "pdf_url": pdf_url,
        "text": text,
        "text_source": "html",
    }


def rbi_one(session, nid, out_dir: Path, want_pdf: bool):
    path = out_dir / "rbi" / f"{nid}.json"
    if path.exists():
        return "skip"
    url = RBI_BASE.format(id=nid)
    html = fetch(session, url)
    if not html:
        return "miss"
    doc = rbi_parse(html, nid, url)
    if not doc:
        return "miss"
    # HTML body is usually the full text. If it's thin, try the PDF.
    if doc["pdf_url"] and (want_pdf or len(doc["text"]) < 1500):
        pdf = fetch(session, doc["pdf_url"], binary=True, timeout=90)
        if pdf:
            ptxt = pdf_to_text(pdf)
            if len(ptxt) > len(doc["text"]):
                doc["text"], doc["text_source"] = ptxt, "pdf"
    if len(doc["text"]) < 300:
        return "miss"
    save_json(path, doc)
    return "ok"


def cmd_rbi(args):
    out = Path(args.out)
    miss_file = out / "rbi" / "_missing.txt"
    miss_file.parent.mkdir(parents=True, exist_ok=True)
    known_miss = set(miss_file.read_text().split()) if miss_file.exists() else set()
    ids = [i for i in range(args.start_id, args.end_id + 1) if str(i) not in known_miss]
    print(f"RBI: {len(ids)} ids to try ({args.start_id}..{args.end_id})")

    session = make_session()
    stats = Counter()
    with ThreadPoolExecutor(max_workers=args.workers) as ex, open(miss_file, "a") as mf:
        futs = {ex.submit(rbi_one, session, i, out, args.pdf): i for i in ids}
        for f in tqdm(as_completed(futs), total=len(futs), desc="RBI"):
            res = f.result()
            stats[res] += 1
            if res == "miss":
                mf.write(f"{futs[f]}\n")
    print("RBI done:", dict(stats))


# --------------------------------------------------------------------------- RBI Master Directions
# Master Directions (RBI's consolidated rulebooks, 2016+) live on their own pages, not under
# NotificationUser.aspx, so the ID scan above never sees them.
RBI_MD_LIST = "https://www.rbi.org.in/Scripts/BS_ViewMasterDirections.aspx"


def rbi_md_list(session):
    """Return [(md_id, date_iso, department, title, url)] from the Master Directions index."""
    html = fetch(session, RBI_MD_LIST) or ""
    soup = BeautifulSoup(html, "lxml")
    rows, seen, dept, cur_date = [], set(), None, None
    for tr in soup.find_all("tr"):
        if tr.find("tr"):  # skip wrapper rows; handle innermost rows only
            continue
        txt = tr.get_text(" ", strip=True)
        a = tr.find("a", href=re.compile(r"BS_ViewMasDirections\.aspx\?id=\d+", re.I))
        if a:
            href = a["href"].strip()
            mid = re.search(r"id=(\d+)", href, re.I).group(1)
            if mid in seen:
                continue
            seen.add(mid)
            title = re.sub(r"\s*\|?\s*\d+\s*kb\s*$", "", a.get_text(" ", strip=True) or txt, flags=re.I)
            rows.append((mid, cur_date, dept, title.strip(), urljoin(RBI_MD_LIST, href)))
        elif DATE_RE.fullmatch(txt):
            cur_date = parse_date(txt)
        elif txt and len(txt) < 90 and not tr.find("a"):
            dept = txt
    return rows


def rbi_md_one(session, row, out_dir: Path):
    mid, list_date, dept, title, url = row
    path = out_dir / "rbi_md" / f"{mid}.json"
    if path.exists():
        return "skip"
    html = fetch(session, url)
    if not html:
        return "miss"
    doc = rbi_parse(html, int(mid), url)
    if not doc:
        return "miss"
    if doc["pdf_url"] and len(doc["text"]) < 1500:
        pdf = fetch(session, doc["pdf_url"], binary=True, timeout=120)
        if pdf:
            ptxt = pdf_to_text(pdf)
            if len(ptxt) > len(doc["text"]):
                doc["text"], doc["text_source"] = ptxt, "pdf"
    if len(doc["text"]) < 300:
        return "miss"
    doc.update({
        "doc_id": f"RBI-MD-{mid}",
        "doc_type": "master_direction",
        "title": title or doc["title"],
        # listing date = latest issue/update of this Master Direction
        "date": list_date or doc["date"],
        "department": dept,
    })
    save_json(path, doc)
    return "ok"


def cmd_rbi_md(args):
    out = Path(args.out)
    session = make_session()
    rows = rbi_md_list(session)
    print(f"RBI Master Directions: {len(rows)} listed")
    (out / "rbi_md").mkdir(parents=True, exist_ok=True)
    (out / "rbi_md" / "_index.json").write_text(json.dumps(rows, indent=1))
    stats = Counter()
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(rbi_md_one, session, r, out) for r in rows]
        for f in tqdm(as_completed(futs), total=len(futs), desc="RBI MD"):
            stats[f.result()] += 1
    print("RBI Master Directions done:", dict(stats))


# --------------------------------------------------------------------------- SEBI
SEBI_LISTING = "https://www.sebi.gov.in/sebiweb/home/HomeAction.do?doListing=yes&sid=1&ssid={ssid}&smid=0"
SEBI_AJAX = "https://www.sebi.gov.in/sebiweb/ajax/home/getnewslistinfo.jsp"
# sid=1 is "Legal"; ssid selects the sub-section. Verify with --probe if counts look wrong.
SEBI_TYPES = {
    "acts": (1, "Acts", "act"),
    "rules": (2, "Rules", "rule"),
    "guidelines": (5, "Guidelines", "guideline"),
    "regulations": (3, "Regulations", "regulation"),
    "master_circulars": (6, "Master Circulars", "master_circular"),
    "circulars": (7, "Circulars", "circular"),
}
# Core law / rulebooks: kept even if first issued before --from-year
RULEBOOK_TYPES = {"act", "rule", "regulation", "guideline", "master_direction"}


def sebi_rows(html: str, base: str):
    """Yield (date_iso, title, url) from a listing table."""
    soup = BeautifulSoup(html, "lxml")
    for tr in soup.find_all("tr"):
        a = tr.find("a", href=True)
        if not a:
            continue
        href = urljoin(base, a["href"])
        if "/legal/" not in href or not href.endswith(".html"):
            continue
        d = parse_date(tr.get_text(" ", strip=True))
        if not d:  # some listings show only the year; URLs carry /mon-yyyy/
            m = re.search(r"/([a-z]{3})-(\d{4})/", href)
            if m and m.group(1) in MONTHS:
                d = date(int(m.group(2)), MONTHS[m.group(1)], 1).isoformat()
        title = a.get("title") or a.get_text(" ", strip=True)
        yield d, title.strip(), href


def sebi_list(session, ssid, label, from_year, probe_dir=None):
    listing_url = SEBI_LISTING.format(ssid=ssid)
    first = fetch(session, listing_url) or ""  # sets cookies + first page
    if probe_dir:
        (probe_dir / f"sebi_listing_ssid{ssid}.html").write_text(first, encoding="utf-8")

    seen, rows = set(), []
    for d, t, u in sebi_rows(first, listing_url):
        if u not in seen:
            seen.add(u)
            rows.append((d, t, u))

    page, stale = 1, 0
    while True:
        data = {
            "nextValue": "1", "next": "n", "search": "", "fromDate": "", "toDate": "",
            "fromYear": "", "toYear": "", "deptId": "", "sid": "1", "ssid": str(ssid),
            "smid": "0", "ssidhidden": str(ssid), "intmid": "-1", "sText": "Legal",
            "ssText": label, "smText": "", "doDirect": str(page),
        }
        # SEBI rejects the AJAX call (HTTP 530) unless it looks like it came from the page.
        ajax_headers = {
            "Referer": listing_url,
            "Origin": "https://www.sebi.gov.in",
            "X-Requested-With": "XMLHttpRequest",
            "Content-Type": "application/x-www-form-urlencoded",
        }
        html = fetch(session, SEBI_AJAX, method="POST", data=data, headers=ajax_headers)
        if probe_dir and page <= 2:
            (probe_dir / f"sebi_ajax_ssid{ssid}_p{page}.html").write_text(html or "", encoding="utf-8")
        if not html:
            break
        new = [(d, t, u) for d, t, u in sebi_rows(html, SEBI_AJAX) if u not in seen]
        if not new:
            stale += 1
            if stale >= 2:
                break
        else:
            stale = 0
        for d, t, u in new:
            seen.add(u)
            rows.append((d, t, u))
        # Listing is newest-first: stop once a whole page is older than from_year
        dated = [d for d, _, _ in new if d]
        if dated and max(dated)[:4] < str(from_year):
            break
        page += 1
        if probe_dir and page > 2:
            break
        if page % 10 == 0:
            print(f"  SEBI {label}: page {page}, {len(rows)} links")
    return rows


def sebi_one(session, row, kind, out_dir: Path):
    d, title, url = row
    key = re.search(r"_(\d+)\.html$", url)
    key = key.group(1) if key else hashlib.md5(url.encode()).hexdigest()[:12]
    path = out_dir / "sebi" / f"{key}.json"
    if path.exists():
        return "skip"
    html = fetch(session, url)
    if not html:
        return "miss"
    soup = BeautifulSoup(html, "lxml")

    h1 = soup.find("h1")
    if h1 and len(h1.get_text(strip=True)) > 5:
        title = h1.get_text(" ", strip=True)
    page_date = d
    h5 = soup.find("h5")
    if h5 and parse_date(h5.get_text()):
        page_date = parse_date(h5.get_text())

    # PDF is usually embedded via an iframe: .../web/?file=https://www.sebi.gov.in/sebi_data/attachdocs/...pdf
    pdf_url = None
    for tag in soup.find_all(["iframe", "a", "embed", "object"]):
        src = tag.get("src") or tag.get("href") or tag.get("data") or ""
        if "file=" in src:
            src = parse_qs(urlparse(src).query).get("file", [src])[0]
        if src.lower().endswith(".pdf") and "sebi_data" in src:
            pdf_url = urljoin(url, src)
            break
    if not pdf_url:
        m = re.search(r"(https?://www\.sebi\.gov\.in)?/?sebi_data/[^'\"\s<>]+?\.pdf", html, re.I)
        if m:
            pdf_url = urljoin("https://www.sebi.gov.in/", m.group(0))

    body = soup.select_one("div.main_full") or soup.select_one("#member-wrapper") or soup.body
    text, source = (html_to_text(body) if body else ""), "html"
    if pdf_url:
        pdf = fetch(session, pdf_url, binary=True, timeout=120)
        if pdf:
            ptxt = pdf_to_text(pdf)
            if len(ptxt) > 200:
                text, source = ptxt, "pdf"
    if len(text) < 200:
        return "miss"

    ref = SEBI_REF_RE.search(text[:3000])
    save_json(path, {
        "doc_id": f"SEBI-{key}",
        "regulator": "SEBI",
        "doc_type": classify(title, kind),
        "title": title,
        "date": page_date or parse_date(text[:2000]),
        "ref_no": ref.group(0) if ref else None,
        "url": url,
        "pdf_url": pdf_url,
        "text": text,
        "text_source": source,
    })
    return "ok"


def cmd_sebi(args):
    out = Path(args.out)
    probe_dir = None
    if args.probe:
        probe_dir = out / "_probe"
        probe_dir.mkdir(parents=True, exist_ok=True)
    session = make_session()
    for t in args.types:
        ssid, label, kind = SEBI_TYPES[t]
        print(f"SEBI: listing {label} (ssid={ssid}) ...")
        # Rulebooks (Acts/Rules/Regulations/Guidelines) stay in force for decades, so keep all.
        rulebook = kind in RULEBOOK_TYPES
        from_year = 1900 if rulebook else args.from_year
        rows = sebi_list(session, ssid, label, from_year, probe_dir)
        rows = [r for r in rows if not r[0] or from_year <= int(r[0][:4]) <= args.to_year]
        print(f"SEBI: {len(rows)} {label} in {args.from_year}-{args.to_year}")
        if args.probe:
            print(f"  probe: raw HTML saved in {probe_dir}; first rows: {rows[:3]}")
            continue
        (out / "sebi").mkdir(parents=True, exist_ok=True)
        (out / "sebi" / f"_index_{t}.json").write_text(json.dumps(rows, indent=1))
        stats = Counter()
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(sebi_one, session, r, kind, out) for r in rows]
            for f in tqdm(as_completed(futs), total=len(futs), desc=f"SEBI {t}"):
                stats[f.result()] += 1
        print(f"SEBI {label} done:", dict(stats))


# --------------------------------------------------------------------------- PACK
_NOISE_LINE = re.compile(
    r"^\s*(\(?\s*[\d.]+\s*[kKmM][bB]\s*\)?|[()]|\d+\s*kb|Page \d+ of \d+|"
    r"Top|Print|Share|Click here.*|Download.*PDF.*|"
    r"(Tel|Phone|Fax)\.?\s*(No\.?)?\s*[:.\-]?\s*[\d\s\-+/()]+|E-?mail\s*(id|ID)?\s*[:\-–]?\s*\S+@\S+)\s*$",
    re.I)

# SEBI's own number sits in the header, before "Dear Sir"/"Subject". Old format
# SEBI/HO/MRD/.../2023/169, new format (2025+) HO/38/30/12(3)2026-MIRSD-POD2/I/25175/2026.
SEBI_OWN_REF_RE = re.compile(
    # year may be a financial year: SEBI/LAD-NRO/GN/2015-16/013; trailing serial kept
    r"\b(SEBI/[A-Z0-9_/.\-()]+/\d{4}(?:-\d{2,4})?/\d+|SEBI/HO/[A-Z0-9_/.\-()]+?/\d+|"
    r"HO/[\w()./\-]+?-[A-Z]+[\w\-]*/\s?[A-Z]/\d+/\d{4}|[A-Z]{2,}/[A-Z0-9/\-]+/\d{4,}(?:-\d{2,4})?(?:/\d+)?)",
    re.I)


def sebi_own_ref(text: str):
    head = re.split(r"Dear Sir|Sir\s*/\s*Madam|Madam\s*/\s*Sir|Subject\s*:|Sub\s*:", text[:2500], 1)[0]
    # "SEBI/ HO/ MIRSD/ DOS3/CIR/P/2019/68": PDFs often put spaces after the slashes
    head = re.sub(r"\s*/\s*", "/", head)
    m = SEBI_OWN_REF_RE.search(head)
    if m:
        return re.sub(r"\s+", "", m.group(0))
    # Gazette-notified regulations: "No. SEBI/LAD-NRO/GN/2023/156.—In exercise of the powers..."
    # (bilingual gazettes print the Hindi version first, so look further in)
    g = re.search(r"No\.\s*(SEBI\s*/\s*LAD\s*-\s*NRO\s*/\s*GN\s*/\s*\d{4}(?:-\d{2,4})?\s*/\s*\d+)", text[:40000])
    return re.sub(r"\s+", "", g.group(1)) if g else None


# Gazette of India page furniture (SEBI regulations are notified in the Gazette)
_HEADER_LINE = re.compile(
    r"^\s*(THE GAZETTE OF INDIA\s*:?\s*EXTRAORDINARY.*|\[?PART\s+[IVX]+\s*[—–-]+\s*SEC\.?\s*\d*\]?.*"
    r"|EXTRAORDINARY|PUBLISHED BY AUTHORITY|REGISTERED NO\.?.*|CG-[A-Z]{2}-E-\d+-\d+"
    r"|No\.\s*\d+\]\s*(NEW DELHI|MUMBAI).*|\d+\s+THE GAZETTE OF INDIA.*|.*THE GAZETTE OF INDIA\s*:\s*EXTRAORDINARY\s*\d*)\s*$",
    re.I)
_RUNNING_HDR = re.compile(r"^(Securities and Exchange Board of India|Reserve Bank of India|"
                          r"Master Circular|Master Direction|SEBI)$", re.I)
# Table-of-contents leaders: "Short title and commencement ........ 4"
_TOC_LEADER = re.compile(r"\s*(\.\s?){6,}\s*\d*\s*$")


def _is_foreign_script(l: str) -> bool:
    """Hindi lines: real Devanagari, or legacy-font Hindi that PDF extraction turns into
    Latin-1 junk like '¼ããÀ¦ããè¾ã ¹ãÆãä¦ã'. English text follows these lines."""
    s = re.sub(r"[\s_.:\-]", "", l)  # ignore form blanks "____" when judging the script
    if not s:
        return False
    deva = len(re.findall(r"[ऀ-ॿ]", s))
    junk = len(re.findall(r"[¡-ÿ‚Œ-ƒ]", s))
    return deva >= 0.2 * len(s) or (len(s) >= 4 and junk >= 0.3 * len(s))


def _drop_page_numbers(lines):
    """Remove PDF page numbers without touching table cells. A bare number line counts as a
    page number only if it continues the page count (previous page + 1) and sits at least
    15 lines after the previous one; a chain must reach 3 pages before anything is dropped.
    Table cells ("100", "0", S.No. columns) don't follow that pattern and are kept."""
    bare = re.compile(r"^[-–]?\s*(\d{1,3})\s*[-–]?$")
    chain, last_n, last_i = [], None, -999
    for i, l in enumerate(lines):
        m = bare.match(l)
        if not m:
            continue
        n = int(m.group(1))
        if last_n is None:
            if n <= 3:
                chain, last_n, last_i = [i], n, i
        elif n == last_n + 1 and i - last_i >= 15:
            chain.append(i)
            last_n, last_i = n, i
    if len(chain) < 3:
        return lines
    drop = set(chain)
    return [l for i, l in enumerate(lines) if i not in drop]


def tidy_text(text: str) -> str:
    """Strip page chrome (PDF-size labels, page numbers, empty filler) and re-join
    sentences that the HTML split at inline links, keeping only regulatory content."""
    lines = [l.strip() for l in text.replace("\xa0", " ").replace("�", "").splitlines()]
    lines = [l for l in lines if not _NOISE_LINE.match(l) and not _HEADER_LINE.match(l)]
    lines = [_TOC_LEADER.sub("", l) if _TOC_LEADER.search(l) and len(l) < 200 else l for l in lines]
    lines = [l for l in lines if not _is_foreign_script(l)]
    # Running page headers: keep the first "Securities and Exchange Board of India" /
    # "Master Circular" letterhead line, drop its repeats on later pages.
    seen_hdr, kept = set(), []
    for l in lines:
        key = l.lower()
        if _RUNNING_HDR.match(l):
            if key in seen_hdr:
                continue
            seen_hdr.add(key)
        kept.append(l)
    lines = kept
    # Gazette masthead (registration no., GI/ code, issue line, stray list markers):
    # if a "NOTIFICATION" line opens the document, start from the issuer line just above it.
    head = lines[:600]
    if any(re.match(r"^(REGD\.?|.*GI/\d{4}|xxxGID)", l, re.I) for l in head[:40]):
        for i, l in enumerate(head):
            if l.upper() == "NOTIFICATION":
                start = i - 1 if i and re.search(r"BOARD|BANK|MINISTRY|GOVERNMENT", head[i - 1], re.I) else i
                lines = lines[start:]
                break
    lines = _drop_page_numbers(lines)
    out = []
    for l in lines:
        if not l:
            if out and out[-1] != "":
                out.append("")
            continue
        prev = out[-1] if out else ""
        # join a fragment onto the previous line if that line was cut mid-sentence
        if prev and not re.search(r"[.:;!?)\]]$", prev) and (
                l[0].islower() or l[0] in ",.;:)" or len(prev) > 60 and not l[0].isdigit()):
            out[-1] = f"{prev} {l}".replace(" ,", ",").replace(" .", ".")
        else:
            out.append(l)
    return re.sub(r"\n{3,}", "\n\n", "\n".join(out)).strip()


def _fy_years(ref):
    """RBI/2005-06/291 -> {2005, 2006}: the calendar years a circular of that FY can carry."""
    m = re.search(r"(\d{4})\s?-\s?\d{2,4}", ref or "")
    return {int(m.group(1)), int(m.group(1)) + 1} if m else None


def rbi_header_date(text):
    """Issue date from the letter header (before 'Dear Sir'), skipping 'Withdrawn' banners."""
    head = re.split(r"Dear Sir|Madam|Sir\s*/|Sirs,", text[:3000], 1)[0]
    head = "\n".join(l for l in head.splitlines() if "withdrawn" not in l.lower())
    return [parse_date(m.group(0)) for m in DATE_RE.finditer(head)]


def repair_rbi(docs):
    """Fix RBI notification dates/refs in place. Notification IDs are issued in time order,
    so a document with no usable date gets the date of its ID-neighbours (date_inferred=True).
    Genuinely old circulars RBI re-posted (e.g. a 1993 directive) keep their real date."""
    for d in docs:
        text = d.get("text", "")
        own = RBI_REF_RE.search(text[:3000])
        d["ref_no"] = re.sub(r"\s+", "", own.group(0)) if own else None
        if not d["ref_no"]:
            dept = RBI_DEPT_REF_RE.search(re.sub(r"\s*([./])\s*", r"\1", text[:3000]))
            d["ref_no"] = re.sub(r"\s+", " ", dept.group(0)).strip() if dept else None
        fy = _fy_years(d["ref_no"]) if own else None
        cands = [c for c in rbi_header_date(text) if c]
        if fy:  # prefer a header date that matches the circular's financial year
            match = [c for c in cands if int(c[:4]) in fy]
            d["date"] = match[0] if match else None
        else:
            d["date"] = cands[0] if cands else d.get("date")

    def nid(d):
        m = re.fullmatch(r"RBI-(\d+)", d["doc_id"])
        return int(m.group(1)) if m else None

    numbered = sorted((x for x in docs if nid(x) is not None), key=nid)
    anchors = [(nid(x), x["date"]) for x in numbered if x["date"] and (x.get("ref_no") or "").startswith("RBI/")]
    ids = [a[0] for a in anchors]
    import bisect
    for d in numbered:
        i, near = nid(d), None
        k = bisect.bisect_left(ids, i)
        neigh = [anchors[j][1] for j in range(max(0, k - 3), min(len(anchors), k + 3))
                 if abs(anchors[j][0] - i) <= 25 and anchors[j][0] != i]
        if neigh:
            near = sorted(neigh)[len(neigh) // 2]
        if not d["date"] and near:
            d["date"], d["date_inferred"] = near, True
        elif d["date"] and near and abs(int(d["date"][:4]) - int(near[:4])) > 1:
            # Date far from neighbours: either an old circular re-posted (keep the real
            # issue date if the doc itself is clearly that old) or a date quoted in the body.
            d["posted_date"] = near
            if not re.search(r"\b(19[5-9]\d|200[0-5])\b", d["title"] + text[:400]):
                d["date"], d["date_inferred"] = near, True


def cmd_pack(args):
    out = Path(args.out)
    docs, seen_hash = [], set()
    drop = Counter()
    raw = []
    for f in sorted(list((out / "rbi").glob("*.json")) + list((out / "rbi_md").glob("*.json"))
                    + list((out / "sebi").glob("*.json"))):
        if f.name.startswith("_"):
            continue
        try:
            raw.append(json.loads(f.read_text(encoding="utf-8")))
        except Exception:  # noqa: BLE001
            drop["bad_json"] += 1
    repair_rbi([d for d in raw if d["doc_id"].startswith("RBI-") and not d["doc_id"].startswith("RBI-MD-")])
    for d in raw:
        if d["doc_id"].startswith("RBI-MD-"):
            own = RBI_REF_RE.search(d.get("text", "")[:3000])
            d["ref_no"] = re.sub(r"\s+", "", own.group(0)) if own else d.get("ref_no")
        d["doc_type"] = classify(d.get("title", ""), d.get("doc_type", "circular"))
        if not d.get("date"):
            drop["no_date"] += 1
            continue
        y = int(d["date"][:4])
        rulebook = d["doc_type"] in RULEBOOK_TYPES
        if y > args.to_year or (y < args.from_year and not rulebook):
            drop["out_of_range"] += 1
            continue
        if d.get("regulator") == "SEBI":
            d["ref_no"] = sebi_own_ref(d.get("text", ""))
        d["text"] = tidy_text(d.get("text", ""))
        # SEBI page shells with no body and no PDF: just "Legal / Legal ▼ / <title>"
        if re.match(r"^Legal\s+Legal\s*▼", d["text"]) and len(d["text"]) < 600:
            drop["empty_page"] += 1
            continue
        if len(d["text"]) < args.min_chars:
            drop["too_short"] += 1
            continue
        # Exact duplicates only (whole text). Amendment versions of the same regulation share
        # their opening pages but differ later; they are distinct documents and are kept.
        h = hashlib.sha1(re.sub(r"\s+", " ", d["text"]).encode()).hexdigest()
        if h in seen_hash:
            drop["duplicate"] += 1
            continue
        seen_hash.add(h)
        d["year"] = y
        d["n_chars"] = len(d["text"])
        docs.append(d)

    docs.sort(key=lambda d: (d["regulator"], d["date"]))

    # Content-only export: one plain-text file per regulation, no HTML or metadata fields.
    txt_root = out / "text"
    for d in docs:
        p = txt_root / d["regulator"] / str(d["year"]) / f'{d["date"]}_{d["doc_id"]}.txt'
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(f'{d["title"]}\n\n{d["text"]}\n', encoding="utf-8")
    with gzip.open(out / "corpus_full.jsonl.gz", "wt", encoding="utf-8") as g:
        for d in docs:
            g.write(json.dumps(d, ensure_ascii=False) + "\n")

    # Stratified sample: even across regulator x year, Master Directions/Circulars favoured
    rng = random.Random(args.seed)
    # 1) Rulebooks (Acts, Rules, Regulations, Guidelines, Master Directions) get a reserved
    #    share of the sample, split evenly RBI/SEBI, since they hold the core obligations.
    # Fixed shares per tier, each split evenly RBI/SEBI and spread across years:
    #   rulebooks (Acts/Rules/Regulations/Guidelines/Master Directions) --rulebook-share,
    #   master circulars --master-share, circulars the rest.
    #   G-Sec auction notices and bid forms are excluded (no regulatory content).
    def tier(d):
        if d["doc_type"] in RULEBOOK_TYPES:
            return "rulebook"
        return "master_circular" if d["doc_type"] == "master_circular" else "circular"

    quotas = {"rulebook": args.rulebook_share, "master_circular": args.master_share}
    quotas["circular"] = 1 - sum(quotas.values())
    sample = []
    for t, share in quotas.items():
        for reg in ("RBI", "SEBI"):
            want = int(round(args.sample * share / 2))
            buckets = defaultdict(list)
            for d in docs:
                if (d["regulator"] == reg and tier(d) == t and d["doc_type"] != "market_notice"
                        and d["year"] >= args.sample_from_year):
                    buckets[d["year"]].append(d)
            for b in buckets.values():
                rng.shuffle(b)
                # within a year prefer base texts / latest consolidations over amendment notices
                b.sort(key=lambda d: 1 if "amendment" in d["title"].lower() else 0)
            keys = sorted(buckets)
            picked = []
            while len(picked) < want and any(buckets[k] for k in keys):
                for k in keys:  # round-robin over years
                    if buckets[k] and len(picked) < want:
                        picked.append(buckets[k].pop(0))
            sample += picked
    rng.shuffle(sample)

    with gzip.open(out / "benchmark_sample.jsonl.gz", "wt", encoding="utf-8") as g:
        for d in sample:
            d = dict(d)
            if len(d["text"]) > args.max_chars:
                d["text"], d["truncated"] = d["text"][: args.max_chars], True
            g.write(json.dumps(d, ensure_ascii=False) + "\n")

    stats = {
        "total_docs": len(docs),
        "dropped": dict(drop),
        "by_regulator": dict(Counter(d["regulator"] for d in docs)),
        "by_type": dict(Counter(f'{d["regulator"]}:{d["doc_type"]}' for d in docs)),
        "by_year": dict(sorted(Counter(d["year"] for d in docs).items())),
        "sample_docs": len(sample),
        "sample_by_regulator": dict(Counter(d["regulator"] for d in sample)),
        "generated": datetime.now().isoformat(timespec="seconds"),
    }
    (out / "stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))
    print(f"\nUpload this file for QnA generation: {out / 'benchmark_sample.jsonl.gz'}")


# --------------------------------------------------------------------------- CLI
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("rbi")
    r.add_argument("--out", default="data")
    r.add_argument("--start-id", type=int, default=2500, help="~2006 starts around here")
    r.add_argument("--end-id", type=int, default=14000)
    r.add_argument("--workers", type=int, default=3)
    r.add_argument("--pdf", action="store_true", help="always pull PDF text too (slower)")

    m = sub.add_parser("rbi_md", help="RBI Master Directions (consolidated rulebooks)")
    m.add_argument("--out", default="data")
    m.add_argument("--workers", type=int, default=3)

    s = sub.add_parser("sebi")
    s.add_argument("--out", default="data")
    s.add_argument("--types", nargs="+", default=["circulars", "master_circulars", "regulations"],
                   choices=list(SEBI_TYPES))
    s.add_argument("--from-year", type=int, default=2006)
    s.add_argument("--to-year", type=int, default=2026)
    s.add_argument("--workers", type=int, default=3)
    s.add_argument("--probe", action="store_true", help="save raw listing HTML and exit")

    k = sub.add_parser("pack")
    k.add_argument("--out", default="data")
    k.add_argument("--from-year", type=int, default=2006)
    k.add_argument("--to-year", type=int, default=2026)
    k.add_argument("--min-chars", type=int, default=200)
    k.add_argument("--max-chars", type=int, default=60000, help="per-doc cap in the upload sample")
    k.add_argument("--sample", type=int, default=800, help="docs in the upload sample")
    k.add_argument("--seed", type=int, default=42)
    k.add_argument("--sample-from-year", type=int, default=0,
                   help="QnA sample only: exclude documents dated before this year, rulebooks included "
                        "(the full corpus still keeps in-force pre-2006 rulebooks)")
    k.add_argument("--master-share", type=float, default=0.2,
                   help="fraction of the sample reserved for Master Circulars")
    k.add_argument("--rulebook-share", type=float, default=0.3,
                   help="fraction of the sample reserved for Acts/Rules/Regulations/Master Directions")

    a = p.parse_args()
    {"rbi": cmd_rbi, "rbi_md": cmd_rbi_md, "sebi": cmd_sebi, "pack": cmd_pack}[a.cmd](a)


if __name__ == "__main__":
    main()
