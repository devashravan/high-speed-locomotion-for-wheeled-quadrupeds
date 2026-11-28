"""Prints only the e-mail / plan of the ChatGPT account Codex CLI is logged in with (no tokens printed)."""
import base64
import json
import os

p = os.path.expanduser("~/.codex/auth.json")
d = json.load(open(p))
tok = (d.get("tokens") or {}).get("id_token") or ""
parts = tok.split(".")
if len(parts) < 2:
    print("auth mode:", d.get("auth_mode") or ("api key" if d.get("OPENAI_API_KEY") else "unknown"))
else:
    pl = parts[1] + "=" * (-len(parts[1]) % 4)
    c = json.loads(base64.urlsafe_b64decode(pl))
    auth = c.get("https://api.openai.com/auth") or {}
    print("email:", c.get("email"))
    print("plan:", auth.get("chatgpt_plan_type"))
print("auth.json modified:", __import__("time").ctime(os.path.getmtime(p)))
