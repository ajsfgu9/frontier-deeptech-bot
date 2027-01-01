from core import *
from core import _feed_state_lock, _forget_feed_cache_headers, _get_feed_cache_headers, _update_feed_cache_headers
from scrapers import (
    DEDICATED_SCRAPERS,
    fetch_rss_with_tls_fallback,
    is_block_page,
    read_capped,
    safe_http_get,
    scrape_single_html_target as _scrape_single_html_target_impl,
)

# =========================
# Source fetchers
# =========================


ARXIV_HEADERS = {
    "User-Agent": "frontier-deeptech-trend-bot/1.0 (contact: your-real-email@example.com)"
}
ARXIV_MAX_RESULTS_HARD_LIMIT = 2000

_arxiv_poll_lock = Lock()
_last_arxiv_fetch_at = None


def _fetch_arxiv_atom(url, max_retries=3, timeout=45):
    """Direct fetch + parse of the arXiv Atom API, bypassing fetch_standard_rss
    so category tags survive."""
    last_exc = None
    for attempt in range(max_retries):
        try:
            resp = safe_http_get(
                url, headers=ARXIV_HEADERS, timeout=(10, timeout), max_bytes=10 * 1024 * 1024, max_seconds=120
            )
            resp.raise_for_status()
            parsed = feedparser.parse(resp.content)
            if not parsed.entries:  # also without a parser error: arXiv now and then answers with an empty page
                raise ValueError(f"arXiv answer has no entries: {parsed.get('bozo_exception')}")
            return parsed.entries
        except Exception as exc:
            last_exc = exc
            log.warning(f"arXiv fetch attempt {attempt + 1}/{max_retries} failed: {redact_secrets(repr(exc))}")
            if attempt < max_retries - 1:
                time.sleep(2 ** attempt)
    log.error(f"arXiv combined fetch failed after {max_retries} attempts: {redact_secrets(repr(last_exc))}")
    return None


def _parse_arxiv_entry(entry, category):
    """Field names here MUST match what fetch_and_enqueue()/insert_item()
    expect (url, source, source_type, published_at, raw_summary)."""
    return {
        "title": clean_text(entry.get("title", "")),
        "url": normalize_url(entry.get("link", "")),
        "source": f"arXiv / {category}",
        "source_type": "research",
        "published_at": entry.get("published", entry.get("updated", utc_now().isoformat())),
        "raw_summary": clean_text(entry.get("summary", ""))[:2200],
        "categories": [t.get("term") for t in entry.get("tags", []) if t.get("term")],
    }


def fetch_arxiv():
    """Fetch ARXIV_RESULTS_PER_CATEGORY items for each configured category
    in a single combined API call, respecting arXiv's max_results <= 2000 limit
    and ARXIV_POLL_MINUTES polling throttle."""
    global _last_arxiv_fetch_at
    items = []
    if not ENABLE_ARXIV or not ARXIV_CATEGORIES:
        return items

    now = utc_now()
    with _arxiv_poll_lock:
        if _last_arxiv_fetch_at is not None:
            elapsed_min = (now - _last_arxiv_fetch_at).total_seconds() / 60.0
            if elapsed_min < ARXIV_POLL_MINUTES:
                log.debug(
                    f"arXiv: skipping poll ({elapsed_min:.1f}m < ARXIV_POLL_MINUTES={ARXIV_POLL_MINUTES}m)."
                )
                return items
        _last_arxiv_fetch_at = now

    combined_query = "(" + " OR ".join(f"cat:{c}" for c in ARXIV_CATEGORIES) + ")"
    max_results = min(
        ARXIV_MAX_RESULTS_HARD_LIMIT,
        max(1, ARXIV_RESULTS_PER_CATEGORY * len(ARXIV_CATEGORIES) * 8),
    )

    params = {
        "search_query": combined_query,
        "start": 0,
        "max_results": max_results,
        "sortBy": "submittedDate",
        "sortOrder": "descending",
    }
    url = "https://export.arxiv.org/api/query?" + urlencode(params)

    raw_entries = _fetch_arxiv_atom(url)
    if raw_entries is None:
        with _arxiv_poll_lock:
            _last_arxiv_fetch_at = None  # failed: try again next round instead of after ARXIV_POLL_MINUTES
        return items

    buckets = {cat: [] for cat in ARXIV_CATEGORIES}
    for entry in raw_entries:
        entry_categories = [t.get("term") for t in entry.get("tags", []) if t.get("term")]
        for cat in ARXIV_CATEGORIES:
            if cat in entry_categories and len(buckets[cat]) < ARXIV_RESULTS_PER_CATEGORY:
                buckets[cat].append(_parse_arxiv_entry(entry, cat))

    for cat, bucketed in buckets.items():
        if len(bucketed) < ARXIV_RESULTS_PER_CATEGORY:
            log.warning(
                f"arXiv / {cat}: only {len(bucketed)} of "
                f"{ARXIV_RESULTS_PER_CATEGORY} requested items found in combined fetch"
            )
        items.extend(bucketed)

    return items


def _fetch_hn_item(session, story_id):
    try:
        response = session.get(
            f"https://hacker-news.firebaseio.com/v0/item/{story_id}.json",
            headers=REQUEST_HEADERS,
            timeout=(8, 15),
        )
        if response.status_code != 200:
            return None
        hit = response.json() or {}
        if hit.get("type") != "story" or hit.get("deleted") or hit.get("dead"):
            return None

        title = clean_text(hit.get("title", ""))
        if not title:
            return None

        link = normalize_url(hit.get("url") or f"https://news.ycombinator.com/item?id={story_id}")
        points = hit.get("score") or 0
        comments = hit.get("descendants") or 0
        created_at = dt.datetime.fromtimestamp(hit.get("time", time.time()), tz=dt.timezone.utc).isoformat()
        text = clean_text(hit.get("text", ""))

        return {
            "title": title,
            "url": link,
            "source": "Hacker News / newest",
            "source_type": "community",
            "published_at": created_at,
            "raw_summary": f"Newest Hacker News story. Points: {points}. Comments: {comments}. Text: {text[:1200]}",
        }
    except Exception as exc:
        log.error(f"HN item {story_id} exception: {redact_secrets(repr(exc))}")
        return None


def fetch_hackernews():
    items = []
    if not ENABLE_HACKERNEWS:
        return items

    try:
        ids_response = requests.get(
            "https://hacker-news.firebaseio.com/v0/newstories.json",
            headers=REQUEST_HEADERS,
            timeout=(10, 20),
        )
        if ids_response.status_code != 200:
            log.warning(f"HN newest IDs failure: {ids_response.status_code} {ids_response.text[:300]}")
            return items
        story_ids = ids_response.json()[:HN_NEW_STORIES_PER_RUN]
    except Exception as exc:
        log.error(f"HN newest IDs exception: {redact_secrets(repr(exc))}")
        return items

    last_seen_id = get_hn_high_water_mark()
    fresh_ids = [sid for sid in story_ids if sid > last_seen_id] if last_seen_id else story_ids
    skipped = len(story_ids) - len(fresh_ids)
    if skipped:
        log.info(f"HN: skipping {skipped} id(s) at or below high-water mark {last_seen_id}.")
    if not fresh_ids:
        return items

    session = requests.Session()
    workers = max(1, min(HN_FETCH_WORKERS, len(fresh_ids)))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(_fetch_hn_item, session, sid) for sid in fresh_ids]
        for future in as_completed(futures):
            result = future.result()
            if result:
                items.append(result)

    set_hn_high_water_mark(max(fresh_ids))
    return items


def fetch_techmeme():
    if not ENABLE_TECHMEME:
        return []
    return fetch_standard_rss(
        "https://www.techmeme.com/feed.xml",
        source_label="Techmeme",
        source_type="technology_news",
        max_items=TECHMEME_MAX_ITEMS,
    )


def _fetch_rss_feed_document(feed_url, source_label=None):
    """Shared conditional-GET + cooldown + Wayback RSS/Atom retrieval core.

    Returns a tuple ``(feed, status)`` where ``status`` is one of
    ``RSSFetchStatus.{OK, NOT_MODIFIED, COOLDOWN, ERROR}``.
    """
    if feed_should_skip_live(feed_url):
        log.info(
            f"RSS feed on cooldown, skipping attempt: {source_label or feed_url}"
        )
        return None, RSSFetchStatus.COOLDOWN

    feed = None
    raw_content = None
    response_headers = None
    live_status = None
    not_modified = False

    request_headers = dict(REQUEST_HEADERS)
    feed_host = urlsplit(feed_url).netloc.lower().lstrip("www.")
    if feed_host in ("github.com", "api.github.com") and is_real_api_key(GITHUB_TOKEN):
        request_headers["Authorization"] = f"Bearer {GITHUB_TOKEN}"

    cached_headers = _get_feed_cache_headers(feed_url)
    if cached_headers.get("etag"):
        request_headers["If-None-Match"] = cached_headers["etag"]
    if cached_headers.get("last_modified"):
        request_headers["If-Modified-Since"] = cached_headers["last_modified"]

    try:
        response = fetch_rss_with_tls_fallback(feed_url, request_headers, timeout=25)
        if response.status_code in (401, 403, 404) and request_headers.pop("Authorization", None):
            log.warning(f"GitHub refused GITHUB_TOKEN for {source_label or feed_url}; reading the public feed without it.")
            response = fetch_rss_with_tls_fallback(feed_url, request_headers, timeout=25)
        live_status = response.status_code
        if response.status_code == 304:
            not_modified = True
            _update_feed_cache_headers(feed_url, getattr(response, "headers", None))
        elif response.status_code == 200:
            raw_content = response.content
            response_headers = getattr(response, "headers", None)
        else:
            log.warning(
                f"RSS live fetch failed for {source_label or feed_url}: HTTP {response.status_code}"
            )
    except requests.exceptions.Timeout:
        log.warning(f"RSS timeout for {source_label or feed_url}.")
    except Exception as exc:
        log.warning(f"RSS requests issue for {source_label or feed_url}: {redact_secrets(repr(exc))}")

    if not_modified:
        feed_record_result(feed_url, success=True)
        return None, RSSFetchStatus.NOT_MODIFIED

    if raw_content:
        try:
            feed = feedparser.parse(raw_content)
            # Only a real feed may be remembered. After an error page with an ETag, every later
            # "304 Not Modified" would look healthy while no story ever arrives.
            if feed.entries or (feed.version and not feed.bozo):
                _update_feed_cache_headers(feed_url, response_headers)
            elif is_block_page(raw_content[:2048].decode("utf-8", errors="ignore")):
                log.warning(f"RSS block/challenge page detected for {source_label or feed_url}.")
        except Exception as exc:
            log.warning(f"RSS feedparser parsing issue for {feed_url}: {redact_secrets(repr(exc))}")
            feed = None

    live_entries_ok = bool(feed and getattr(feed, "entries", None))
    feed_record_result(feed_url, success=live_entries_ok)

    if not live_entries_ok:
        reason = (
            "blocked/challenge page or malformed feed"
            if raw_content is not None
            else f"status {live_status or 'request failed'}"
        )
        log.warning(
            f"RSS live path yielded no entries for {source_label or feed_url}"
            f" ({reason}). Trying Wayback Machine..."
        )
        try:
            wb_api_url = f"https://archive.org/wayback/available?url={feed_url}"
            wb_resp = safe_http_get(wb_api_url, timeout=(8, 12), max_bytes=256 * 1024)
            if wb_resp.status_code == 200:
                snapshots = wb_resp.json().get("archived_snapshots", {})
                if "closest" in snapshots and snapshots["closest"].get("available"):
                    snapshot_url = re.sub(
                        r"/web/(\d+)/",
                        r"/web/\1id_/",
                        snapshots["closest"]["url"].replace("http://", "https://"),
                    )
                    log.info(
                        f"Wayback snapshot found for {source_label or feed_url}. Fetching..."
                    )
                    snap_resp = safe_http_get(
                        snapshot_url, headers=REQUEST_HEADERS, timeout=(10, 20), max_bytes=5 * 1024 * 1024
                    )
                    if snap_resp.status_code == 200:
                        wb_feed = feedparser.parse(snap_resp.content)
                        if getattr(wb_feed, "entries", None):
                            feed = wb_feed
        except Exception as wb_exc:
            log.info(
                f"Wayback Machine RSS fallback failed for {feed_url}: {redact_secrets(repr(wb_exc))}"
            )

    if not feed or not getattr(feed, "entries", None):
        return None, RSSFetchStatus.ERROR

    return feed, RSSFetchStatus.OK


# A feed's first max_items entries are always read. Entries further down must be this young: many blogs keep
# years of posts in their feed, and these would come out as news as soon as the newest ones are known.
FEED_BACKLOG_DAYS = 3


def _in_feed_backlog(entry):
    stamp = entry.get("published_parsed") or entry.get("updated_parsed")
    return bool(stamp) and time.time() - calendar.timegm(stamp) < FEED_BACKLOG_DAYS * 86400


def fetch_standard_rss(
    feed_url, source_label=None, source_type="rss", max_items=25, return_result=False
):
    """Fetch an RSS/Atom feed with browser headers, conditional GET,
    cooldown tracking, unseen-aware pagination past entry #12, and Wayback fallback.
    """
    max_items = max_items or 25
    feed, status = _fetch_rss_feed_document(feed_url, source_label=source_label)
    if status != RSSFetchStatus.OK or feed is None:
        return RSSFetchResult([], status) if return_result else []

    items = []
    valid_entries_seen = 0
    source_name = source_label or (
        clean_text(feed.feed.get("title", feed_url))
        if getattr(feed, "feed", None)
        else feed_url
    )
    scan_limit = max(max_items * 5, 100)
    for position, entry in enumerate(getattr(feed, "entries", [])[:scan_limit]):
        title = clean_text(entry.get("title", ""))
        link = normalize_url(entry.get("link", ""))
        if not title or not link:
            continue
        valid_entries_seen += 1
        if position >= max_items and not _in_feed_backlog(entry):
            continue

        summary = clean_text(entry.get("summary", entry.get("description", "")))
        if is_url_known(link, item={"title": title, "raw_summary": summary}):
            continue
        if len(items) >= max_items:
            _forget_feed_cache_headers(feed_url)  # read the rest next round
            break
        items.append({
            "title": title,
            "url": link,
            "source": f"RSS / {source_name}",
            "source_type": source_type,
            "published_at": entry.get(
                "published", entry.get("updated", utc_now().isoformat())
            ),
            "raw_summary": summary[:2200],
        })

    final_status = RSSFetchStatus.OK if valid_entries_seen > 0 else RSSFetchStatus.EMPTY
    return RSSFetchResult(items, final_status) if return_result else items


def fetch_standard_rss_2(
    feed_url, source_label=None, source_type="custom_rss", max_items=None, return_result=False
):
    """Enriched RSS/Atom fetcher: extracts <content:encoded>, tags/categories,
    author, and handles stubs while scanning past already-seen entries."""
    max_items = max_items or 25
    feed, status = _fetch_rss_feed_document(feed_url, source_label=source_label)
    if status != RSSFetchStatus.OK or feed is None:
        return RSSFetchResult([], status) if return_result else []

    items = []
    valid_entries_seen = 0
    source_name = source_label or (
        clean_text(feed.feed.get("title", feed_url))
        if getattr(feed, "feed", None)
        else feed_url
    )
    session = requests.Session()
    scan_limit = max(max_items * 5, 100)

    for position, entry in enumerate(getattr(feed, "entries", [])[:scan_limit]):
        title = clean_text(entry.get("title", ""))
        link = normalize_url(entry.get("link", ""))
        if not title or not link:
            continue
        valid_entries_seen += 1
        if position >= max_items and not _in_feed_backlog(entry):
            continue

        body = ""
        if "content" in entry and entry.content and isinstance(entry.content, list):
            body = clean_text(entry.content[0].get("value", ""))
        if not body:
            body = clean_text(entry.get("summary", entry.get("description", "")))
        if is_url_known(link, item={"title": title, "raw_summary": body}):
            continue
        if len(items) >= max_items:
            _forget_feed_cache_headers(feed_url)  # read the rest next round
            break

        tags = []
        if "tags" in entry and entry.tags:
            for t in entry.tags:
                term = clean_text(t.get("term", ""))
                if term and term not in tags:
                    tags.append(term)

        author = clean_text(entry.get("author", entry.get("dc_creator", "")))

        if len(body) < 120 and link:
            meta_snippet = fetch_webpage_summary_snippet(session, link, timeout=6)
            if meta_snippet and len(meta_snippet) > len(body):
                body = f"{body} (Lead: {meta_snippet})" if body else meta_snippet

        substance = []
        if tags:
            substance.append(f"Tags: {', '.join(tags[:6])}")
        if author:
            substance.append(f"Author: {author}")
        if body:
            substance.append(f"Summary: {body[:2200]}")

        items.append({
            "title": title,
            "url": link,
            "source": f"RSS / {source_name}",
            "source_type": source_type,
            "published_at": entry.get(
                "published", entry.get("updated", utc_now().isoformat())
            ),
            "raw_summary": " | ".join(substance) if substance else title,
        })

    final_status = RSSFetchStatus.OK if valid_entries_seen > 0 else RSSFetchStatus.EMPTY
    return RSSFetchResult(items, final_status) if return_result else items


# =========================
# Expanded source fetchers
# =========================


def split_fallback_urls(url_value):
    raw = str(url_value or "")
    return [part.strip() for part in raw.split(";;") if part.strip()]


def _should_allow_homepage_fallback(feed_url):
    """Avoid scraping generic platform homepages (e.g. github.com) when a sub-feed fails."""
    parsed = urlsplit(str(feed_url or ""))
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        return False
    host = parsed.netloc.lower().lstrip("www.")
    if host in NO_HOMEPAGE_FALLBACK_HOSTS:
        return False
    if host in DEDICATED_SCRAPERS:
        return True
    path_clean = parsed.path.strip("/").lower()
    return path_clean in ("", "feed", "rss", "atom", "rss.xml", "feed.xml", "atom.xml", "index.xml", "rss.rss")


def _fetch_feed_specs_common(specs, source_type, max_items_per_feed, rss_fetcher):
    """Fetch a list of (label, url_spec) feeds, falling back to HTML scraping
    ONLY when RSS genuinely fails on a single-publisher site — never on 304,
    cooldown, or multi-tenant hosts like github.com.
    """
    items = []
    for label, feed_url in specs:
        total_for_label = 0
        healthy_ok = False
        unchanged = False
        skipped_cooldown = False
        candidate_urls = split_fallback_urls(feed_url)

        for candidate_url in candidate_urls:
            try:
                result = rss_fetcher(
                    candidate_url,
                    source_label=label,
                    source_type=source_type,
                    max_items=max_items_per_feed,
                    return_result=True,
                )
                if result.status == RSSFetchStatus.NOT_MODIFIED:
                    log.info(
                        f"{source_type} feed: 0 new items from {label}"
                        " (HTTP 304 Not Modified; skipping fallback)"
                    )
                    unchanged = True
                    break
                if result.status == RSSFetchStatus.COOLDOWN:
                    skipped_cooldown = True
                    continue
                if result.status == RSSFetchStatus.OK:
                    healthy_ok = True

                fetched = result.items
                log.info(f"{source_type} feed: {len(fetched)} new item(s) from {label}")
                items.extend(fetched)
                total_for_label += len(fetched)
                if healthy_ok:
                    break
            except Exception as exc:
                log.error(
                    f"{source_type} issue for {label} / {candidate_url}: {redact_secrets(repr(exc))}"
                )

        if (
            total_for_label == 0
            and not healthy_ok
            and not unchanged
            and not skipped_cooldown
            and candidate_urls
        ):
            if _should_allow_homepage_fallback(candidate_urls[0]):
                parsed_root = urlsplit(candidate_urls[0])
                root_url = f"{parsed_root.scheme}://{parsed_root.netloc}/"
                log.warning(
                    f"{source_type}: RSS failed for {label};"
                    f" falling back to HTML scraper on {root_url}"
                )
                scraped_fallback = scrape_single_html_target(label, root_url, max_items_per_feed)
                items.extend(scraped_fallback)
            else:
                log.warning(
                    f"{source_type}: RSS failed for {label} ({candidate_urls[0]}); "
                    "skipping site-root HTML fallback to avoid unrelated homepage scraping."
                )
    return items


def fetch_feed_specs(specs, source_type, max_items_per_feed):
    return _fetch_feed_specs_common(
        specs, source_type, max_items_per_feed, fetch_standard_rss
    )


def fetch_feed_specs_2(specs, source_type, max_items_per_feed):
    return _fetch_feed_specs_common(
        specs, source_type, max_items_per_feed, fetch_standard_rss_2
    )


def fetch_webpage_summary_snippet(session, url, timeout=6, max_bytes=262144):
    """Bounded streaming fallback scraper to grab OpenGraph or meta description for short stubs."""
    try:
        with session.get(
            url,
            headers=REQUEST_HEADERS,
            timeout=(min(timeout, 5), timeout),
            stream=True,
        ) as resp:
            if resp.status_code != 200:
                return ""
            content_type = (resp.headers.get("Content-Type") or "").lower()
            if content_type and not any(
                ct in content_type for ct in ("text/html", "application/xhtml", "text/plain")
            ):
                return ""
            content_len = resp.headers.get("Content-Length")
            if content_len:
                try:
                    if int(content_len) > 10 * 1024 * 1024:
                        return ""
                except ValueError:
                    pass

            head = read_capped(resp, max_bytes, time.monotonic() + 2 * timeout, stop_at=b"</head>")
            html_text = head.decode("utf-8", errors="replace")

        og_match = re.search(
            r'<meta\s+[^>]*property=[\'"]og:description[\'"][^>]*content=[\'"]([^\'"]+)[\'"]',
            html_text,
            re.IGNORECASE,
        ) or re.search(
            r'<meta\s+[^>]*content=[\'"]([^\'"]+)[\'"][^>]*property=[\'"]og:description[\'"]',
            html_text,
            re.IGNORECASE,
        )
        if og_match:
            return clean_text(og_match.group(1))

        meta_match = re.search(
            r'<meta\s+[^>]*name=[\'"]description[\'"][^>]*content=[\'"]([^\'"]+)[\'"]',
            html_text,
            re.IGNORECASE,
        ) or re.search(
            r'<meta\s+[^>]*content=[\'"]([^\'"]+)[\'"][^>]*name=[\'"]description[\'"]',
            html_text,
            re.IGNORECASE,
        )
        if meta_match:
            return clean_text(meta_match.group(1))
    except Exception:
        pass
    return ""


def fetch_specialist_rss():
    if not ENABLE_SPECIALIST_RSS:
        return []
    specs = get_feed_specs("SPECIALIST_RSS_FEEDS", DEFAULT_SPECIALIST_RSS_FEEDS)
    return fetch_feed_specs_2(specs, "specialist_media", SPECIALIST_RSS_MAX_ITEMS_PER_FEED)


def fetch_supply_chain_rss():
    if not ENABLE_SUPPLY_CHAIN_RSS:
        return []
    specs = get_feed_specs("SUPPLY_CHAIN_RSS_FEEDS", DEFAULT_SUPPLY_CHAIN_RSS_FEEDS)
    return fetch_feed_specs(specs, "supply_chain_media", SUPPLY_CHAIN_RSS_MAX_ITEMS_PER_FEED)


def scrape_single_html_target(label, target, max_items=None):
    """Dispatch to dedicated per-source scrapers or universal browser-impersonated HTML scraper."""
    return _scrape_single_html_target_impl(
        label,
        target,
        max_items=max_items or HTML_SCRAPER_MAX_ITEMS_PER_SITE,
        normalize_url_fn=normalize_url,
    )


def fetch_universal_html_scrapers():
    """Fetches and parses articles from all sites defined in HTML_SCRAPER_TARGETS
    with per-target failure cooldowns."""
    if not ENABLE_HTML_SCRAPER:
        return []

    targets = get_feed_specs("HTML_SCRAPER_TARGETS", DEFAULT_HTML_SCRAPER_TARGETS)
    all_scraped_items = []

    for label, target in targets:
        cooldown_key = f"html::{target}"
        if feed_should_skip_live(cooldown_key):
            log.info(f"html_scraper on cooldown, skipping '{label}'")
            continue
        try:
            site_items = scrape_single_html_target(label, target, HTML_SCRAPER_MAX_ITEMS_PER_SITE)
            feed_record_result(cooldown_key, success=bool(site_items))
            all_scraped_items.extend(site_items)
        except Exception as exc:
            feed_record_result(cooldown_key, success=False)
            log.error(f"html_scraper error scraping '{label}': {redact_secrets(repr(exc))}")

    return all_scraped_items


def fetch_sec_edgar():
    """Search all SEC EDGAR filings via EFTS full-text search for Frontier Deep-Tech signals."""
    items = []
    if not ENABLE_SEC_EDGAR or not SEC_EFTS_QUERY:
        return items

    headers = {
        "User-Agent": SEC_USER_AGENT,
        "Accept": "application/json",
    }
    now_utc = utc_now()
    start_dt = (now_utc - dt.timedelta(days=max(1, SEC_LOOKBACK_DAYS))).strftime("%Y-%m-%d")
    end_dt = now_utc.strftime("%Y-%m-%d")
    allowed_forms = {f.strip().upper() for f in SEC_FORMS if f.strip()}

    params = {
        "q": SEC_EFTS_QUERY,
        "startdt": start_dt,
        "enddt": end_dt,
    }
    if allowed_forms:
        params["forms"] = ",".join(sorted(allowed_forms))

    url = "https://efts.sec.gov/LATEST/search-index"

    try:
        response = requests.get(url, params=params, headers=headers, timeout=(10, 25))
        if response.status_code != 200:
            log.warning(f"SEC EFTS issue: {response.status_code} {response.text[:160]}")
            return items

        data = response.json() or {}
        if "errorType" in data:
            log.warning(f"SEC EFTS query error: {data.get('errorMessage', data.get('errorType'))}")
            return items

        hits = (data.get("hits") or {}).get("hits") or []
        seen_accessions = set()

        for hit in hits:
            if len(items) >= SEC_MAX_ITEMS_PER_FETCH:
                break

            src = hit.get("_source") or {}
            adsh = clean_text(src.get("adsh", ""))
            if not adsh or adsh in seen_accessions:
                continue

            form = clean_text(src.get("form", "")).upper()
            root_forms = [clean_text(rf).upper() for rf in (src.get("root_forms") or [])]
            if allowed_forms and form not in allowed_forms and not any(rf in allowed_forms for rf in root_forms):
                continue

            ciks = src.get("ciks") or []
            if not ciks:
                continue
            cik_int = str(int(re.sub(r"\D", "", str(ciks[0])) or 0))
            adsh_nodash = adsh.replace("-", "")
            hit_id = hit.get("_id", "")
            filename = hit_id.split(":", 1)[1] if ":" in hit_id else ""

            if filename:
                filing_url = normalize_url(f"https://www.sec.gov/Archives/edgar/data/{cik_int}/{adsh_nodash}/{filename}")
            else:
                filing_url = normalize_url(f"https://www.sec.gov/Archives/edgar/data/{cik_int}/{adsh_nodash}/{adsh}-index.htm")

            display_names = src.get("display_names") or []
            company_label = clean_text(display_names[0]) if display_names else f"CIK {ciks[0]}"
            file_date = clean_text(src.get("file_date", ""))
            period_ending = clean_text(src.get("period_ending", ""))
            file_desc = clean_text(src.get("file_description", "") or src.get("file_type", ""))
            sics = [clean_text(s) for s in (src.get("sics") or []) if s]
            form_items = [clean_text(it) for it in (src.get("items") or []) if it]

            seen_accessions.add(adsh)

            title_desc = f": {file_desc}" if file_desc and file_desc.upper() != form else ""
            title = f"{company_label} - Form {form}{title_desc} ({file_date})"

            summary_parts = [f"Filer: {company_label}", f"Form: {form}", f"Filed: {file_date}"]
            if period_ending:
                summary_parts.append(f"Period: {period_ending}")
            if sics:
                summary_parts.append(f"SIC: {', '.join(sics)}")
            if form_items:
                summary_parts.append(f"8-K Items: {', '.join(form_items)}")
            if file_desc:
                summary_parts.append(f"Document: {file_desc}")

            items.append({
                "title": title,
                "url": filing_url,
                "source": "SEC EDGAR / Full-Text Search",
                "source_type": "sec_filing",
                "published_at": f"{file_date}T00:00:00+00:00" if file_date else utc_now().isoformat(),
                "raw_summary": " | ".join(summary_parts)[:2200],
            })

        log.info(f"sec_edgar: {len(items)} frontier filings matched via EFTS ({start_dt} to {end_dt})")
    except Exception as exc:
        log.error(f"SEC EDGAR EFTS exception: {redact_secrets(repr(exc))}")

    return items
