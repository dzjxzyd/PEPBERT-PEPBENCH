import json, sys, urllib.request
def get(u):
    return json.load(urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "curl/8"}), timeout=20))
for r in sys.argv[1:]:
    try:
        m = get(f"https://api.github.com/repos/{r}"); t = get(f"https://api.github.com/repos/{r}/git/trees/{m['default_branch']}?recursive=1")
        f = [x for x in t["tree"] if x["type"] == "blob"]
        print(f"=== {r} | branch {m['default_branch']} | pushed {m['pushed_at'][:10]} | {len(f)} files, {sum(x['size'] for x in f)/1e6:.0f} MB | licence {(m.get('license') or {}).get('spdx_id')}")
        for x in sorted(f, key=lambda x: -x["size"])[:26]: print(f"   {x['size']:>12,} {x['path']}")
    except Exception as e: print(f"=== {r} NOT AVAILABLE: {e}")
