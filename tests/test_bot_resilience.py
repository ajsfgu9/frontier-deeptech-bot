import datetime as dt
import logging
import os
import sys
import tempfile
import threading
import unittest
from urllib.parse import parse_qs, urlsplit
from unittest.mock import MagicMock, patch

import app
import core
import fetchers
import scrapers


class TestFrontierDeeptechResilience(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db_path = os.path.join(self.tmpdir.name, "test.db")
        core.DB_PATH = self.db_path
        app.DB_PATH = self.db_path
        if hasattr(core._thread_local, "conn"):
            try:
                core._thread_local.conn.close()
            except Exception:
                pass
            core._thread_local.conn = None
        core.CANDIDATE_QUEUE.clear()
        core.SEEN_URLS_CACHE.clear()
        core.SEEN_FINGERPRINTS_CACHE.clear()
        core.FEED_FAILURE_STATE.clear()
        app._llm_backoff_until = None
        app._llm_consecutive_outages = 0
        app._last_llm_outage_alert_at = None
        app._llm_outage_announced = False
        app._last_verdict_at = None
        fetchers._last_arxiv_fetch_at = None
        core.init_db()

    def tearDown(self):
        if hasattr(core._thread_local, "conn") and core._thread_local.conn is not None:
            core._thread_local.conn.close()
            core._thread_local.conn = None
        self.tmpdir.cleanup()

    def test_redact_secrets_strips_telegram_token_url(self):
        msg = "HTTPSConnectionPool: Max retries exceeded with url: /bot123456:ABC-SECRET_TOKEN/sendMessage"
        scrubbed = core.redact_secrets(msg)
        self.assertNotIn("123456:ABC-SECRET_TOKEN", scrubbed)
        self.assertIn("/bot<REDACTED>/sendMessage", scrubbed)

    def test_traceback_in_the_log_hides_the_token(self):
        try:
            raise OSError("https://api.telegram.org/bot123456:SECRET/sendMessage")
        except OSError:
            record = logging.LogRecord("bot", logging.ERROR, __file__, 1, "Job failed", (), sys.exc_info())
        core.SecretRedactionFilter().filter(record)
        line = logging.Formatter().format(record)
        self.assertIn("Traceback", line)
        self.assertNotIn("SECRET", line)

    def test_redaction_leaves_ordinary_addresses_alone(self):
        url = "https://example.com/bottleneck/bots?page=2"
        self.assertEqual(core.redact_secrets(url), url)

    def test_failing_first_run_does_not_stop_the_bot(self):
        with patch.object(app, "run_pipeline", side_effect=RuntimeError("boom")), patch.object(
            app, "send_telegram"
        ), patch.object(app, "BackgroundScheduler") as scheduler, patch.object(
            app.time, "sleep", side_effect=KeyboardInterrupt
        ), self.assertLogs(app.log, "ERROR"):
            app.main()
        scheduler.return_value.start.assert_called_once()

    def test_escape_html_attr_preserves_query_entities_and_quotes(self):
        raw_url = 'https://example.com/news?a=1&region=us&section=bio&copy=2&q="test"'
        escaped = core.escape_html_attr(raw_url)
        self.assertIn("&amp;region=us", escaped)
        self.assertIn("&amp;section=bio", escaped)
        self.assertIn("&amp;copy=2", escaped)
        self.assertIn("&quot;test&quot;", escaped)
        self.assertNotIn("®", escaped)
        self.assertNotIn("§", escaped)
        self.assertNotIn("©", escaped)

    def test_clean_text_strips_html_without_eating_math_inequalities(self):
        raw = "<p>Achieves <b>2x</b> gain when x < 5 and y > 2</p>"
        cleaned = core.clean_text(raw)
        self.assertEqual(cleaned, "Achieves 2x gain when x < 5 and y > 2")

    def test_clean_text_removes_only_real_tags(self):
        for text in ("for n<N the link runs at >1 TB/s", "std::vector<int> beats List<String>", "a <b and c> d"):
            self.assertEqual(core.clean_text(text), text)
        markup = '<p class="lead">A &lt;b&gt;bold&lt;/b&gt; claim<br/> with a <a href="https://example.com/?a=1">link</a></p>'
        self.assertEqual(core.clean_text(markup), "A bold claim with a link")
        self.assertEqual(core.clean_text("half an emoji \ud83d here"), "half an emoji here")

    def test_parse_valid_score_rejects_out_of_range(self):
        self.assertEqual(core.parse_valid_score(8.5), 8.5)
        self.assertIsNone(core.parse_valid_score(85))
        self.assertIsNone(core.parse_valid_score(-1))
        self.assertIsNone(core.parse_valid_score(float("nan")))
        self.assertIsNone(core.parse_valid_score(float("inf")))

    def test_llm_outage_preserves_queue_without_burning_retries(self):
        items = [
            {
                "title": f"Breakthrough {i}",
                "url": f"https://example.com/item-{i}",
                "source": "Test",
                "source_type": "rss",
                "raw_summary": "Detailed scientific mechanism " * 10,
                "_enqueued_at": core.utc_now().isoformat(),
            }
            for i in range(5)
        ]
        core.CANDIDATE_QUEUE.extend(items)
        core.db_enqueue_pending(items)

        with patch.object(app, "classify_batch", return_value=None), patch.object(
            app, "send_telegram", return_value=True
        ) as mock_tg:
            app.drain_queue()

        self.assertEqual(len(core.CANDIDATE_QUEUE), 5)
        self.assertTrue(all(it.get("_retry_count", 0) == 0 for it in core.CANDIDATE_QUEUE))
        self.assertIsNotNone(app._llm_backoff_until)
        mock_tg.assert_called_once()

        core.CANDIDATE_QUEUE.clear()
        core.SEEN_URLS_CACHE.clear()
        core.SEEN_FINGERPRINTS_CACHE.clear()
        restored = core.load_pending_queue()
        self.assertEqual(restored, 5)
        self.assertEqual(len(core.CANDIDATE_QUEUE), 5)

    def _judge(self, titles, answer):
        """Flush until nothing is left. answer(batch) stands in for the LLM. Returns status -> number of stories."""
        items = [
            {"title": title, "url": f"https://example.com/judge-{n}", "raw_summary": "Measured figures. " * 10}
            for n, title in enumerate(titles)
        ]
        core.db_enqueue_pending(items)
        core.CANDIDATE_QUEUE.extend(items)
        with patch.object(app, "classify_batch", side_effect=answer), patch.object(app.time, "sleep"), patch.object(
            app, "send_telegram", return_value=True
        ) as self.telegram:
            app.drain_queue()
            app.drain_queue()  # one call stops after a few flushes
        return dict(core.connect_db().execute("SELECT status, count(*) FROM processed_urls GROUP BY status").fetchall())

    def test_story_the_llm_declines_does_not_hold_up_the_others(self):
        def answer(batch):
            if any(item["title"] == "declined" for item in batch):
                return app._REFUSED
            return [{"index": n, "relevant": True, "score": 7.2} for n in range(len(batch))]

        titles = [f"Story number {n}" for n in range(11)]
        self.assertEqual(self._judge([*titles[:3], "declined", *titles[3:]], answer), {"accepted": 11, "failed_permanent": 1})
        self.telegram.assert_not_called()

    def test_story_that_breaks_the_answer_does_not_hold_up_the_others(self):
        def answer(batch):
            if any(item["title"] == "breaks the answer" for item in batch):
                return None
            return [{"index": n, "relevant": True, "score": 7.2} for n in range(len(batch))]

        titles = [f"Story number {n}" for n in range(11)]
        self.assertEqual(self._judge([*titles[:3], "breaks the answer", *titles[3:]], answer), {"accepted": 11})

    def test_story_with_an_invalid_score_is_asked_again(self):
        scores = iter([85, "8/10", 7.2])
        self.assertEqual(
            self._judge(["Story"], lambda batch: [{"index": 0, "relevant": True, "score": next(scores)}]), {"accepted": 1}
        )

    def test_one_outage_and_one_recovery_message_per_hour(self):
        with patch.object(app, "send_telegram", return_value=True) as telegram:
            for _ in range(5):
                app._notify_llm_outage_if_due(3)
                app._notify_llm_recovery_if_needed()
        self.assertEqual(telegram.call_count, 2)

    def test_outage_and_recovery_messages_are_repeated_until_telegram_takes_them(self):
        with patch.object(app, "send_telegram", side_effect=[False, True, False, True]) as telegram:
            for _ in range(3):
                app._notify_llm_outage_if_due(3)
            for _ in range(3):
                app._notify_llm_recovery_if_needed()
        self.assertEqual(telegram.call_count, 4)

    def test_declined_content_is_told_apart_from_an_outage(self):
        answer = {"candidates": [{"finishReason": "PROHIBITED_CONTENT"}]}
        self.assertTrue(app._is_refusal(*app._extract_llm_text("gemini", answer)[1]))
        answer = {"choices": [{"finish_reason": "content_filter", "message": {"content": ""}}]}
        self.assertTrue(app._is_refusal(*app._extract_llm_text("openrouter", answer)[1]))
        self.assertTrue(app._is_refusal(400, "Content Exists Risk"))
        self.assertTrue(app._is_refusal(403, "Your input was flagged"))
        self.assertFalse(app._is_refusal(400, "API key not valid"))
        self.assertFalse(app._is_refusal(503, "The model is overloaded"))

    def test_rate_limit_does_not_split_the_batches(self):
        for status, embedded in ((429, False), (503, False), (200, True)):
            sizes, busy = [], iter([False, True, True, False, True, False])

            def post(url, json=None, **_):
                sizes.append(len(app.json.loads(json["messages"][1]["content"])["items"]))
                answer = {"results": [{"index": n, "relevant": False, "score": 2} for n in range(sizes[-1])]}
                body = {"choices": [{"message": {"content": app.json.dumps(answer)}}]}
                if next(busy):
                    body = {"error": {"code": 429, "message": "rate limit"}}
                    return MagicMock(status_code=status, text="rate limit", json=lambda: body)
                return MagicMock(status_code=200, text="ok", json=lambda: body)

            size = app.LLM_BATCH_SIZE
            items = [{"title": f"Story {status} {embedded} {n}", "url": f"https://example.com/{status}{embedded}{n}"} for n in range(3 * size)]
            with patch.object(app.requests, "post", side_effect=post), patch.object(app.time, "sleep"), patch.object(
                app, "_get_llm_execution_plan", return_value=[("openrouter", "a-model")]
            ), patch.object(app, "LLM_MODEL_MAX_RETRIES", 1):
                result = app.classify_and_insert(items)
            self.assertEqual(sizes, [size] * 6)
            self.assertEqual((result["processed"], result["failed_items"], result["suspect_items"]), (3 * size, [], []))

    def test_digest_isolates_poison_item_and_marks_good_batches(self):
        for idx in range(3):
            core.insert_item(
                {
                    "title": f"Digest Story {idx}",
                    "url": f"https://example.com/d-{idx}",
                    "source": "Test",
                    "source_type": "rss",
                    "category": "Bio",
                    "hardware_domain": "biotech",
                    "bottleneck_addressed": "editing",
                    "specific_tech": "CRISPR",
                    "relevance_score": 7.2,
                    "why_it_matters": "Detail",
                    "ai_revolution_thesis": "Thesis",
                    "telegram_summary": "Summary",
                    "raw_summary": "Raw",
                    "raw_llm_json": "{}",
                }
            )

        def fake_send(msg, return_status=False):
            if "d-1" in msg and "d-0" in msg:
                return (False, True) if return_status else False
            if "d-1" in msg:
                return (False, True) if return_status else False
            return (True, False) if return_status else True

        with patch.object(core, "send_telegram", side_effect=fake_send):
            sent = core.send_digest()

        self.assertEqual(sent, 2)
        conn = core.connect_db()
        rows = {r["url"]: r["digest_sent"] for r in conn.execute("SELECT url, digest_sent FROM items").fetchall()}
        self.assertEqual(rows["https://example.com/d-0"], 1)
        self.assertEqual(rows["https://example.com/d-1"], -1)
        self.assertEqual(rows["https://example.com/d-2"], 1)

    def test_account_errors_leave_alerts_and_digest_pending(self):
        for n, score in enumerate((9.0, 7.2)):
            core.insert_item({"title": f"Story {n}", "url": f"https://example.com/t-{n}", "relevance_score": score})
        answers = ((401, "Unauthorized"), (403, "Forbidden: bot was kicked"), (400, "Bad Request: chat not found"))
        for code, text in answers:
            with self.subTest(text), patch.multiple(
                core, TELEGRAM_BOT_TOKEN="1:test", TELEGRAM_CHAT_ID="1"
            ), patch.object(core.time, "sleep"), patch.object(
                core.requests, "post", return_value=MagicMock(status_code=code, text=text)
            ) as post:
                core.flush_pending_alerts()
                core.send_digest()
                self.assertTrue(post.called)
                rows = core.connect_db().execute("SELECT sent_alert, digest_sent FROM items").fetchall()
                self.assertEqual([tuple(row) for row in rows], [(0, 0), (0, 0)])

    def test_refused_alert_is_skipped_only_if_telegram_takes_others(self):
        def send(message, **kwargs):
            return (False, True) if "Refused" in message else (True, False)

        def status(title):
            return core.connect_db().execute("SELECT sent_alert FROM items WHERE title = ?", (title,)).fetchone()[0]

        alert = {"relevance_score": 9.0}
        core.insert_item({**alert, "title": "Refused", "url": "https://example.com/refused"})
        with patch.object(core, "send_telegram", side_effect=send):
            core.flush_pending_alerts()
            self.assertEqual(status("Refused"), 0)
            core.insert_item({**alert, "title": "Accepted", "url": "https://example.com/accepted"})
            core.flush_pending_alerts()
        self.assertEqual((status("Refused"), status("Accepted")), (-1, 1))

    def test_fingerprint_ttl_and_stub_upgrade(self):
        stub = {
            "title": "Weekly Deep-Tech Column",
            "url": "https://example.com/w1",
            "source": "HN",
            "source_type": "community",
            "raw_summary": "Newest Hacker News story. Points: 1. Comments: 0. Text: ",
        }
        core.mark_url_processed(stub, "rejected_stub")
        fp = core.item_fingerprint(stub)

        self.assertTrue(core.processed_url_exists(stub["url"], item=stub))
        rich = dict(stub, raw_summary="Detailed experimental report with quantitative benchmarks " * 5)
        self.assertFalse(core.processed_url_exists(rich["url"], item=rich))
        self.assertFalse(core.processed_fingerprint_exists(fp, item=rich))

        old_ts = (core.utc_now() - dt.timedelta(days=core.FINGERPRINT_TTL_DAYS + 2)).isoformat()
        conn = core.connect_db()
        conn.execute(
            "UPDATE processed_fingerprints SET status = 'rejected', last_seen_at = ? WHERE content_fingerprint = ?",
            (old_ts, fp),
        )
        conn.commit()
        self.assertFalse(core.processed_fingerprint_exists(fp, item=stub))

    def test_no_github_homepage_fallback_and_arxiv_max_results_cap(self):
        self.assertFalse(fetchers._should_allow_homepage_fallback("https://github.com/org/repo/releases.atom"))
        self.assertTrue(fetchers._should_allow_homepage_fallback("https://spacenews.com/feed/"))

        captured_urls = []

        def fake_arxiv_atom(url, **kwargs):
            captured_urls.append(url)
            return []

        orig_per_cat = fetchers.ARXIV_RESULTS_PER_CATEGORY
        fetchers.ARXIV_RESULTS_PER_CATEGORY = 20
        try:
            with patch.object(fetchers, "_fetch_arxiv_atom", side_effect=fake_arxiv_atom):
                fetchers.fetch_arxiv()
                # Second immediate call should be throttled by ARXIV_POLL_MINUTES
                fetchers.fetch_arxiv()
        finally:
            fetchers.ARXIV_RESULTS_PER_CATEGORY = orig_per_cat

        self.assertEqual(len(captured_urls), 1)
        max_res = int(parse_qs(urlsplit(captured_urls[0]).query)["max_results"][0])
        self.assertLessEqual(max_res, 2000)

    def test_slow_source_is_collected_by_the_next_round(self):
        release = threading.Event()
        starts = []

        def slow_source():
            starts.append(1)
            if len(starts) > 1:
                return []
            release.wait(10)
            return [{"title": "Late story", "url": "https://example.com/late"}]

        quiet = ("arxiv", "techmeme", "specialist_rss", "supply_chain_rss", "universal_html_scrapers", "sec_edgar")
        with patch.multiple(
            app,
            FETCH_SOURCE_TIMEOUT_SECONDS=0.1,
            fetch_hackernews=slow_source,
            **{f"fetch_{name}": list for name in quiet},
        ):
            self.assertEqual(app.fetch_all_sources(), [])
            self.assertEqual(app.fetch_all_sources(), [])
            self.assertEqual(len(starts), 1, "a source that is still running must not start twice")
            release.set()
            app._running_fetches["hackernews"].result(timeout=5)
            self.assertEqual([item["title"] for item in app.fetch_all_sources()], ["Late story"])

    def test_failed_arxiv_poll_is_repeated_next_round(self):
        with patch.object(fetchers, "safe_http_get", side_effect=OSError("down")) as get, patch.object(fetchers.time, "sleep"):
            fetchers.fetch_arxiv()
            requests_per_round = get.call_count
            fetchers.fetch_arxiv()
        self.assertEqual(get.call_count, 2 * requests_per_round)

    def test_refused_github_token_falls_back_to_the_public_feed(self):
        feed = (
            b"<rss version='2.0'><channel><item><title>v1.2 released</title>"
            b"<link>https://github.com/o/r/releases/tag/v1.2</link></item></channel></rss>"
        )
        tokens = []

        def get(url, headers, **kwargs):
            tokens.append(headers.get("Authorization"))
            return MagicMock(status_code=401 if tokens[-1] else 200, headers={}, content=feed)

        with patch.object(fetchers, "GITHUB_TOKEN", "expired"), patch.object(
            fetchers, "fetch_rss_with_tls_fallback", side_effect=get
        ):
            items = fetchers.fetch_standard_rss("https://github.com/o/r/releases.atom", max_items=5)
        self.assertEqual(tokens, ["Bearer expired", None])
        self.assertEqual(len(items), 1)

    def test_jina_markdown_extracts_article_excerpt(self):
        md = (
            "[Novel Solid-State Battery Reaches 500 Wh/kg](https://www.nanowerk.com/newsid=12345.php)\n\n"
            "Researchers demonstrated a sulfide-based solid electrolyte achieving 500 Wh/kg over 1,000 cycles "
            "without dendrite formation at room temperature.\n\n"
            "[Another Breakthrough Story Heading Here](https://www.nanowerk.com/newsid=12346.php)\n"
        )
        items = scrapers._parse_markdown_links(
            md,
            "https://www.nanowerk.com/",
            "Nanowerk",
            r"/newsid=\d+\.php",
            scrapers.re.compile(r"/about"),
            10,
        )
        self.assertEqual(len(items), 2)
        self.assertIn("sulfide-based solid electrolyte", items[0]["raw_summary"])

    def _read_feed(self, *versions):
        """How many stories each round reads, with one version of the feed per round. A version is a list of
        (number, age in days). Like a real server, this one answers 304 as long as the feed is the same."""
        counts = []
        for version in versions:
            etag = f'"{hash(tuple(version))}"'
            entries = "".join(
                f"<item><title>Post {n}</title><link>https://example.com/post-{n}</link>"
                f"<pubDate>{core.utc_now() - dt.timedelta(days=age):%a, %d %b %Y %H:%M:%S GMT}</pubDate></item>"
                for n, age in version
            )
            body = f"<rss version='2.0'><channel>{entries}</channel></rss>".encode()

            def get(url, headers, **kwargs):
                if headers.get("If-None-Match") == etag:
                    return MagicMock(status_code=304, headers={})
                return MagicMock(status_code=200, headers={"ETag": etag}, content=body)

            with patch.object(fetchers, "fetch_rss_with_tls_fallback", side_effect=get):
                items = fetchers.fetch_standard_rss("https://example.com/feed", max_items=12)
            for item in items:
                core.mark_url_processed(item, "rejected")
            counts.append(len(items))
        return counts

    def test_busy_feed_is_read_over_several_rounds(self):
        posts = [(n, 0) for n in range(30)]
        self.assertEqual(self._read_feed(posts, posts, posts, posts), [12, 12, 6, 0])

    def test_old_posts_further_down_are_not_news(self):
        posts = [(n, 1) for n in range(12)] + [(n, 200) for n in range(12, 50)]
        self.assertEqual(self._read_feed(posts, [(99, 0)] + posts), [12, 1])

    def test_error_page_with_etag_does_not_count_as_a_healthy_feed(self):
        url = "https://example.com/blocked-feed"
        page = MagicMock(status_code=200, headers={"ETag": '"x"'}, content=b"<html><title>Just a moment...</title></html>")
        with patch.object(fetchers, "fetch_rss_with_tls_fallback", return_value=page), patch.object(
            fetchers, "safe_http_get", side_effect=OSError("no archived copy")
        ):
            result = fetchers.fetch_standard_rss(url, return_result=True)
        self.assertEqual(result.status, core.RSSFetchStatus.ERROR)
        self.assertFalse(core._get_feed_cache_headers(url), "the next round would get a 304 and call the feed healthy")

    def test_feed_that_mentions_a_block_page_is_still_a_feed(self):
        feed = (
            b"<rss version='2.0'><channel><item><title>Just a moment... how bot checks work</title>"
            b"<link>https://example.com/bot-checks</link></item></channel></rss>"
        )
        answer = MagicMock(status_code=200, headers={}, content=feed)
        with patch.object(fetchers, "fetch_rss_with_tls_fallback", return_value=answer):
            self.assertEqual(len(fetchers.fetch_standard_rss("https://example.com/feed-2")), 1)

    def test_headline_only_story_counts_as_new_once_its_text_is_there(self):
        url = "https://example.com/short-then-long"
        core.mark_url_processed({"title": "Story", "url": url, "raw_summary": ""}, "rejected_stub")
        self.assertTrue(core.is_url_known(url, item={"title": "Story", "raw_summary": ""}))
        self.assertFalse(core.is_url_known(url, item={"title": "Story", "raw_summary": "Measured figures. " * 20}))

    def test_snippet_skips_binary_content_type(self):
        resp = MagicMock()
        resp.status_code = 200
        resp.headers = {"Content-Type": "application/octet-stream", "Content-Length": "314572800"}
        resp.__enter__.return_value = resp
        resp.__exit__.return_value = False
        session = MagicMock()
        session.get.return_value = resp

        snippet = fetchers.fetch_webpage_summary_snippet(session, "https://example.com/huge.bin")
        self.assertEqual(snippet, "")
        resp.iter_content.assert_not_called()
        self.assertEqual(resp.raw.mock_calls, [], "the body must stay unread")

    @staticmethod
    def _found(n, **changes):
        return {
            "title": f"Interconnect result number {n}",
            "url": f"https://example.com/story-{n}",
            "source": "Test",
            "source_type": "rss",
            "raw_summary": f"Measured bandwidth and power of design {n}. " * 5,
            **changes,
        }

    def _accepted_titles(self, found):
        """One fetch and the flushes after it, with an LLM that accepts everything."""

        def accept(batch):
            return [{"index": n, "relevant": True, "score": 7.2} for n in range(len(batch))]

        with patch.object(app, "fetch_all_sources", return_value=found), patch.object(
            app, "classify_batch", side_effect=accept
        ), patch.object(app.time, "sleep"), patch.object(app, "send_telegram", return_value=True):
            app.run_pipeline()
        return [row["title"] for row in core.connect_db().execute("SELECT title FROM items ORDER BY id")]

    def test_stories_beyond_the_queue_limit_wait_in_sqlite(self):
        with patch.object(app, "CANDIDATE_QUEUE_MAX", 3), patch.object(core, "CANDIDATE_QUEUE_MAX", 3):
            self.assertEqual(len(self._accepted_titles([self._found(n) for n in range(5)])), 5)
        waiting = core.connect_db().execute("SELECT count(*) FROM pending_queue").fetchone()[0]
        self.assertEqual(waiting, 0)

    def test_one_broken_character_costs_no_story(self):
        found = [self._found(0), self._found(1, title="Half an emoji \ud83d in the title"), self._found(2)]
        self.assertEqual(len(self._accepted_titles(found)), 3)

    def test_headline_only_copy_is_not_reported_twice(self):
        full = self._found(1)
        headline = self._found(1, url="https://example.com/forum-1", raw_summary="")
        self.assertEqual(self._accepted_titles([headline, full]), [full["title"]])
        self.assertFalse(core.insert_item({**headline, "relevance_score": 9.0}), "the same title is stored already")


if __name__ == "__main__":
    unittest.main()
