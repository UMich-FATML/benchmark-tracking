#!/usr/bin/env python
from __future__ import annotations



import utils as u

def extract_discoverphysics(url: str) -> u.ScoreMap:
    for df in u.rendered_tables(url, wait_ms=6000):
        cols = {str(c) for c in df.columns}
        model_col = next((c for c in cols if c.lower() == "model"), None)
        score_col = next((c for c in cols if "pass@5" in c.lower()), None)
        if model_col and score_col:
            return u.table_scores(df, model_col, score_col, percent=True)
    return u.OrderedDict()


def main() -> int:
    code = u.reject_cli_args()
    if code is not None:
        return code
    u.emit_score_row("DiscoverPhysics", extract_discoverphysics)
    return 0
if __name__ == "__main__":
    raise SystemExit(main())
