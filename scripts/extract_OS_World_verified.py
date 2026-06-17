#!/usr/bin/env python
from __future__ import annotations

import re
import time
from playwright.sync_api import sync_playwright

import utils as u

_OSWORLD_RETRY_WAIT_SECONDS = 2


def _osworld_leaderboard_text(url: str) -> str:
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True)
        page = browser.new_page()
        page.goto(url, wait_until="networkidle", timeout=45_000)
        page.wait_for_timeout(3_000)
        text = page.locator("table").nth(2).inner_text(timeout=10_000)
        browser.close()
    return text


def _parse_osworld_scores(text: str) -> u.ScoreMap:
    pattern = re.compile(
        r"(?m)^\s*(\d+)(?: \*)?\s*\n\n\t([^\n]+).*?\n\t\n(\d+(?:\.\d+)?)(?:±\d+(?:\.\d+)?)?%",
        re.S,
    )
    scores: dict[str, float] = {}
    for rank, model, score_text in pattern.findall(text):
        label = u.clean_label(model)
        if label in scores:
            label = f"{label} (rank {rank})"
        scores[label] = float(score_text) / 100.0
    return u.ordered(scores)


def extract_osworld(url: str) -> u.ScoreMap:
    for attempt in range(3):
        scores = _parse_osworld_scores(_osworld_leaderboard_text(url))
        if scores or attempt == 2:
            return scores
        time.sleep(_OSWORLD_RETRY_WAIT_SECONDS)
    return u.OrderedDict()


def main() -> int:
    code = u.reject_cli_args()
    if code is not None:
        return code
    u.emit_score_row("OS World verified", extract_osworld)
    return 0
if __name__ == "__main__":
    raise SystemExit(main())
