import json
import urllib.request
from pathlib import Path

key = Path(r"c:\Users\localadmin\Downloads\criclive\.env").read_text().split("CRICKETDATA_API_KEY=")[1].split()[0]

for ep in ["currentMatches", "matches"]:
    url = f"https://api.cricapi.com/v1/{ep}?apikey={key}&offset=0"
    d = json.loads(urllib.request.urlopen(url, timeout=30).read())
    data = d.get("data", [])
    info = d.get("info", {})
    print(f"=== {ep}: {len(data)} rows, totalRows={info.get('totalRows')} ===")
    india = [
        m
        for m in data
        if any("india" in t.lower() or "england" in t.lower() for t in m.get("teams", []))
    ]
    print("India/England in first page:", len(india))
    for m in india[:8]:
        print(f"  {m.get('date')} | {m.get('name')[:70]} | {m.get('status')}")
    dates = sorted({m.get("date", "") for m in data})
    print("Date range on page 0:", dates[0] if dates else "?", "->", dates[-1] if dates else "?")
    print()

# paginate currentMatches for india england
all_matches = []
for offset in range(0, 150, 25):
    url = f"https://api.cricapi.com/v1/currentMatches?apikey={key}&offset={offset}"
    d = json.loads(urllib.request.urlopen(url, timeout=30).read())
    batch = d.get("data", [])
    if not batch:
        break
    all_matches.extend(batch)

print(f"Total currentMatches fetched: {len(all_matches)}")
ind_eng = [
    m
    for m in all_matches
    if "india" in m.get("name", "").lower() and "england" in m.get("name", "").lower()
]
print("India vs England entries:", len(ind_eng))
for m in ind_eng:
    print(f"  {m.get('date')} | {m.get('name')} | {m.get('status')}")
