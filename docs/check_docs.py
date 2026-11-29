"""Check local documentation links and search metadata without network access.

Run from any directory: python docs/check_docs.py
This validates source structure; it does not establish hosting or indexing status.
"""
from html.parser import HTMLParser
import json
from pathlib import Path
import re
from urllib.parse import unquote, urlsplit
import xml.etree.ElementTree as ET


ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
CANONICAL = "https://wuumd2018.github.io/Phase-Screen-Wavefront-Studio/"
REPOSITORY = "https://github.com/WuUMD2018/Phase-Screen-Wavefront-Studio"


class Document(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.ids, self.links, self.assets, self.headings = [], [], [], []
        self.canonical, self.metadata, self.scripts, self.json_text = [], {}, [], []
        self.in_json = False
        self.tables = self.captions = self.titles = 0
        self.title_text = []
        self.in_title = False
        self.errors = []

    def handle_starttag(self, tag, attrs):
        attributes = dict(attrs)
        if "id" in attributes:
            self.ids.append(attributes["id"])
        if re.fullmatch("h[1-6]", tag):
            self.headings.append(tag)
        if tag == "a":
            self.links.append(attributes.get("href"))
        if tag == "link":
            target = self.canonical if attributes.get("rel") == "canonical" else self.assets
            target.append(attributes.get("href"))
        if tag == "meta":
            key = attributes.get("name", attributes.get("property"))
            if key:
                self.metadata[key] = attributes.get("content", "")
        if tag == "img":
            self.assets.append(attributes.get("src"))
            if "alt" not in attributes:
                self.errors.append("An image has no alt attribute.")
        if tag == "script":
            self.scripts.append(attributes.get("type"))
            self.in_json = attributes.get("type") == "application/ld+json"
        if tag == "table":
            self.tables += 1
        if tag == "caption":
            self.captions += 1
        if tag == "th" and attributes.get("scope") not in ("row", "col", "rowgroup", "colgroup"):
            self.errors.append("A table header is missing its scope.")
        if tag == "title":
            self.titles += 1
            self.in_title = True

    def handle_endtag(self, tag):
        if tag == "script":
            self.in_json = False
        if tag == "title":
            self.in_title = False

    def handle_data(self, data):
        if self.in_json:
            self.json_text.append(data)
        if self.in_title:
            self.title_text.append(data)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_target(url, source, *, ids=None):
    require(bool(url), f"Missing link target in {source.name}")
    parts = urlsplit(url)
    require(parts.scheme not in ("javascript", "data"), f"Non-crawlable link in {source.name}: {url}")
    repository_prefix = REPOSITORY + "/blob/main/"
    if url.startswith(repository_prefix):
        path = ROOT / unquote(urlsplit(url[len(repository_prefix):]).path)
        require(path.is_file(), f"Repository source link has no local file: {url}")
    elif not parts.scheme and not parts.netloc:
        path = source.parent / unquote(parts.path) if parts.path else source
        require(path.exists(), f"Local link target missing from {source.name}: {url}")
        if parts.fragment and ids is not None and path.resolve() == source.resolve():
            require(unquote(parts.fragment) in ids, f"Section target missing: {url}")


def main():
    page = DOCS / "index.html"
    document = Document()
    document.feed(page.read_text(encoding="utf-8"))
    require(not document.errors, "; ".join(document.errors))
    require(len(document.ids) == len(set(document.ids)), "Duplicate HTML id attributes.")
    require(document.headings.count("h1") == 1, "Exactly one H1 is required.")
    require(document.titles == 1 and "".join(document.title_text).strip(), "A single nonempty page title is required.")
    require(document.tables == document.captions, "Every documentation table needs a caption.")
    require(document.scripts == ["application/ld+json"], "Only the JSON-LD metadata script is expected.")
    for key in ("description", "viewport", "og:title", "og:description", "twitter:card", "twitter:description"):
        require(document.metadata.get(key), f"Missing metadata: {key}")
    require("noindex" not in document.metadata.get("robots", "").lower(), "Unexpected noindex directive.")
    require(document.canonical == [CANONICAL], "Canonical URL is missing or inconsistent.")
    require(document.metadata.get("og:url") == CANONICAL, "Open Graph URL differs from canonical.")
    for url in document.links + document.assets:
        check_target(url, page, ids=document.ids)
    data = json.loads("".join(document.json_text))
    require(data.get("@context") == "https://schema.org", "Unexpected JSON-LD context.")
    require(data.get("@type") == "SoftwareSourceCode", "Unexpected JSON-LD type.")
    require(data.get("url") == CANONICAL, "JSON-LD URL differs from canonical.")
    require(data.get("codeRepository") == REPOSITORY, "JSON-LD repository URL is inconsistent.")
    sitemap = ET.parse(DOCS / "sitemap.xml")
    locations = sitemap.findall(".//{http://www.sitemaps.org/schemas/sitemap/0.9}loc")
    require([item.text for item in locations] == [CANONICAL], "Sitemap does not contain the expected canonical page.")
    require((DOCS / ".nojekyll").is_file(), "Missing .nojekyll file.")
    markdown_links = 0
    for path in (ROOT / "README.md", DOCS / "SEO.md"):
        text = path.read_text(encoding="utf-8")
        for url in re.findall(r"!?\[[^\]]*\]\(([^\s)]+)\)", text):
            check_target(url, path)
            markdown_links += 1
    print(f"PASS: {len(document.links)} HTML links, {len(document.assets)} assets, "
          f"{markdown_links} Markdown links, unique sections, table semantics, JSON-LD, canonical and sitemap.")
    print("Hosting, public HTTP status, browser layout and indexing require separate verification.")


if __name__ == "__main__":
    main()
