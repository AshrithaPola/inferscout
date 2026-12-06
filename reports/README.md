# Reports

`index.html` is a static report of everything measured and predicted so far: the T4 fingerprint, the Phase 1 serving benchmarks, the charts, the Phase 2 quality comparison, the predictor's accuracy on the real runs, the recommendation, and the predictions on record. It is built only from committed files.

Regenerate after new results are committed:

```bash
inferscout html-report                      # writes reports/index.html, charts linked from charts/t4/
inferscout html-report --embed-images --out /tmp/inferscout_report.html   # one standalone file to share
```

Open `index.html` from a clone (the chart links are relative). GitHub shows HTML files as source, not rendered.

The header records the date and the commit the report was built from. That commit is the one before the report's own commit, because the report is generated before it is committed.
