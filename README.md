# ORB Continuation Screener

Scans the NYSE/NASDAQ common-stock universe each evening (GitHub Actions) using
Alpaca daily bars, applies the validated entry parameters, and publishes a watchlist of
names *set up* for an opening-range-high break the next session.

Output: `output/candidates.csv` and a phone-friendly page at `docs/index.html`
(served via GitHub Pages).

## Setup (once)
1. Create a **public** repo (public = unlimited free Actions minutes) and add these files.
2. **Settings → Secrets and variables → Actions → New repository secret**
   - `APCA_API_KEY_ID` = your Alpaca API key ID
   - `APCA_API_SECRET_KEY` = your Alpaca secret key
   - *(optional)* add a **Variable** `MAX_SYMBOLS` for local testing only. The nightly workflow explicitly scans the full universe.
3. **Settings → Pages → Source: GitHub Actions.**
   Your watchlist will live at `https://<you>.github.io/<repo>/`.
4. **Actions tab → enable workflows.** Click **Run workflow** to test now.

## Schedule
Runs at `02:00 UTC, Tuesday–Saturday`, processing the preceding Monday–Friday US
session. This avoids the Portfolio Manager ORB (22:15 UTC) and market conditions
(23:00 UTC) scheduled jobs. Manual runs may still overlap other Alpaca jobs. It can also be started manually from the Actions tab. The overnight ORB job uses Alpaca historical SIP bars; obsolete daily, burst, anticipation and universe workflows are manual-only.

## Credit budget
The Alpaca fetcher batches symbols and stays below the configured historical-data
request limit. For local tests only, set `MAX_SYMBOLS` to a smaller number.

## Parameters
Edit the `P = dict(...)` block in `screener.py`:
`ADR_MAX, RUNUP_MIN, RUNUP_MAX, PRICE_MIN, BASE_MIN, RUNUP_LB, MA_TOL`.
