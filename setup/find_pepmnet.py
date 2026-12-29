import json, urllib.request
def get(u): return json.load(urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "curl/8"}), timeout=20))
for q in ("PepMNet", "PepMNet+in:readme"):
    for r in get(f"https://api.github.com/search/repositories?q={q}&per_page=10")["items"]: print("GitHub hit:", r["full_name"], "|", r["pushed_at"][:10], "|", (r["description"] or "")[:90])
for r in get("https://api.github.com/users/BilodeauGroup/repos?per_page=60"): print("BilodeauGroup repo:", r["name"], "|", r["pushed_at"][:10], "|", (r["description"] or "")[:90])
t = get("https://api.github.com/repos/BilodeauGroup/PepFoundry/git/trees/master?recursive=1")
for x in t["tree"]:
    if x["type"] == "blob" and x["path"].rsplit(".", 1)[-1] in ("py", "pt", "pth", "ipynb", "md", "toml", "yml", "ckpt", "pkl"): print(f"PepFoundry {x['size']:>10,} {x['path']}")
