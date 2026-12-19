24h Scanner (XAUUSD, BTCUSD, GBPCAD, USDCHF, WTI, EURUSD) → Discord

ZLMA Trend Levels + daily traditional pivots on 15m bars, running around the clock (Asia, London, New York). Each alert is tagged with its session (UTC-based, approximate).

Setup is the same as the stock scanner: new repo, upload files (keep .github/workflows/scan.yml), add secret DISCORD_WEBHOOK_URL, set Settings → Actions → General → Workflow permissions → Read and write, then Actions → 24h Scanner → Run workflow.

Edit symbols.txt to change markets. Format: yahoo_symbol,display_name,ny|utc.

Notes

Yahoo gives futures for gold/oil (GC=F, CL=F), not spot/CFD. Prices and pivots can differ from your broker's XAUUSD/WTI by a few dollars/cents. Try XAUUSD=X / USOIL-style symbols if you prefer, but check data quality.
Daily pivot day starts 17:00 New York for FX/gold/oil, 00:00 UTC for BTC.
Markets are closed on weekends (except BTC), so those runs just report 0 alerts.
Free Yahoo data can lag a few minutes. Not financial advice.
