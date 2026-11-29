# Publishing and maintaining the static documentation

`docs/index.html` is a complete public documentation page implemented with semantic
HTML and local CSS. It has no JavaScript dependency, package manager, build process,
analytics, or third-party font request. The JSON-LD script is machine-readable
metadata; it is not executable application code.

These repository files prepare the documentation for hosting. They do not enable
GitHub Pages, prove that a URL is live, submit a sitemap, or guarantee search indexing.

## Preview locally

From the repository root, run:

```bash
python -m http.server 8000 --bind 127.0.0.1 --directory docs
```

Open [the local documentation preview](http://127.0.0.1:8000/) in a browser.
The page also opens directly from `docs/index.html`; serving it makes HTTP and link
checks easier. Stop the server with Ctrl+C when finished.

Run the standard-library documentation check before publishing:

```bash
python docs/check_docs.py
```

It checks local links, section targets, this repository's source-file links,
basic table semantics, JSON-LD parsing, metadata, and canonical/sitemap consistency.
It does not contact external sites or replace a browser layout check.

## Enable GitHub Pages

For this repository, the intended public address is:

[https://wuumd2018.github.io/Phase-Screen-Wavefront-Studio/](https://wuumd2018.github.io/Phase-Screen-Wavefront-Studio/)

After the files are committed and pushed to `main`, a repository administrator or
maintainer can open **Settings → Pages**, select **Deploy from a branch**, choose
**main** and **/docs**, and save. Check the Pages deployment result and its reported
URL before advertising the documentation as live. The empty `docs/.nojekyll` file
keeps the supplied HTML and assets as static files. This follows the
[GitHub Pages publishing-source instructions](https://docs.github.com/en/pages/getting-started-with-github-pages/configuring-a-publishing-source-for-your-github-pages-site).

This directory intentionally has no `CNAME`. If a custom domain or different
repository name is adopted, update every canonical and social URL, JSON-LD `@id`
and `url`, and sitemap entry before publishing.

## Included discovery and accessibility features

| Feature | Location / purpose |
| --- | --- |
| Descriptive title and description | `index.html` head; summarize the actual software |
| Canonical URL | One expected Pages URL, consistently used in metadata and sitemap |
| Semantic document | One H1, ordered headings, landmarks, captions, table headers, and meaningful link text |
| Crawlable navigation | Actual `<a href="…">` links; no script-only routes |
| Structured data | `SoftwareSourceCode` JSON-LD with repository, Python runtime, upstream sources, and license links |
| Social metadata | Open Graph fields and a Twitter summary card; no fabricated preview image, ratings, or endorsements |
| XML sitemap | `sitemap.xml` lists the canonical HTML page; section fragments are not separate pages |
| Responsive layout | Local CSS, visible keyboard focus, skip link, readable narrow-screen tables, and print styles |

Content and links are present in the initial HTML response. Google documents
standard anchor links and descriptive link text as the reliable crawlable form;
see [Google's link guidance](https://developers.google.com/search/docs/crawling-indexing/links-crawlable).
The page uses clear subject-specific wording rather than keyword lists. See the
[SEO Starter Guide](https://developers.google.com/search/docs/fundamentals/seo-starter-guide)
for the distinction between useful content and ranking guarantees.

`SoftwareSourceCode` describes the source repository using the
[Schema.org definition](https://schema.org/SoftwareSourceCode). It does not by itself
promise a Google rich result. Keep structured claims consistent with the visible
page. Do not add invented ratings, download counts, authors, citations, test results,
or release versions to obtain richer search presentation.

## Sitemap and robots.txt scope

After deployment, verify the
[expected sitemap URL](https://wuumd2018.github.io/Phase-Screen-Wavefront-Studio/sitemap.xml).
It uses the absolute canonical URL and omits an unverified `lastmod` date. If a real
modification date is added, update it only when the page's substantive content changes.
Google's [sitemap guidance](https://developers.google.com/search/docs/crawling-indexing/sitemaps/build-sitemap)
describes sitemap submission and canonical URL selection.

There is deliberately no `docs/robots.txt`. A file published at
`/Phase-Screen-Wavefront-Studio/robots.txt` cannot control crawling for the
`wuumd2018.github.io` host. A controlling robots file belongs at
`https://wuumd2018.github.io/robots.txt`, which is outside this project Pages path.
If the owner maintains that host-root site, its existing policies must be checked
there. See [Google's robots.txt location rules](https://developers.google.com/crawling/docs/robots-txt/create-robots-txt).
The documentation itself does not request `noindex`.

## Verify after publication

1. Confirm the public page returns HTTP 200 and loads `styles.css` and `favicon.svg`.
2. View page source to confirm the text, headings, source-code links, canonical URL,
   and JSON-LD are present without executing JavaScript.
3. Test keyboard navigation, the skip link, zoomed text, and a narrow viewport.
4. Parse the JSON-LD and inspect it with the [Schema.org validator](https://validator.schema.org/).
5. Verify an appropriate URL-prefix property in Search Console if you administer
   the site; inspect the live URL and submit the deployed sitemap.
6. Check indexing reports over time. A valid page or sitemap does not guarantee
   crawling, inclusion, a specific snippet, or a search position.

## Keep scientific content accurate

When model defaults, GUI labels, supported Python versions, or design-candidate
rules change, update both `README.md` and `docs/index.html`. Keep detailed equations
and assumptions in `docs/SENSOR_MODELS.md`. Publish measured examples together with
their complete configuration, seed, diagnostics, and numerical evidence. Retain
nonconvergence, unavailable RMS, and rejected designs in strong-turbulence reports.
Do not relabel noiseless simulation as experimental validation.
