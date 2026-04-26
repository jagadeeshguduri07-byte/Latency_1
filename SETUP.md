# Multi-Agent Assistant v4.0 — Setup Guide

## What This Does
A terminal-based AI assistant that routes your query to the right agent instantly,
with full 4-stage latency tracking printed after every response.

```
You → Router → Agent → Tool/LLM → Response
       L1        L2       L3         L4 (end-to-end)
```

## Agents Available
| Route    | Trigger examples                        | What it does                         |
|----------|-----------------------------------------|--------------------------------------|
| WEATHER  | "weather in Mumbai", "temperature Vizag"| Fetches live weather from wttr.in    |
| SONG     | "play Believer", "play song by Arijit"  | Opens YouTube search in browser      |
| CONTACT  | "Raju number", "Krishna phone"          | Looks up from local contacts dict    |
| PRODUCT  | "best laptop under 60000", "buy TV"     | Opens Flipkart + gives search links  |
| RESEARCH | "what is ML?", "explain blockchain"     | Calls Groq LLM for a plain answer    |

---

## Step 1 — Install dependencies

```bash
pip install openai pyautogen
```

> If you see a flaml warning, it's harmless and silenced automatically.

---

## Step 2 — Set your Groq API Key

**Option A — .env file (recommended)**

Create a file named `.env` in the same folder as `assistant_agent.py`:

```
GROQ_API_KEY=gsk_xxxxxxxxxxxxxxxxxxxxxxxxxxxx
```

**Option B — Environment variable**

```bash
# Linux / macOS
export GROQ_API_KEY=gsk_xxxxxxxxxxxxxxxxxxxxxxxxxxxx

# Windows CMD
set GROQ_API_KEY=gsk_xxxxxxxxxxxxxxxxxxxxxxxxxxxx

# Windows PowerShell
$env:GROQ_API_KEY="gsk_xxxxxxxxxxxxxxxxxxxxxxxxxxxx"
```

> Get a free key at: https://console.groq.com

---

## Step 3 — Run it

```bash
python assistant_agent.py
```

You'll see:

```
  Groq key loaded  ✓  (prefix=gsk_…, length=56)
  Self-tests passed  (11 cases)

══════════════════════════════════════════════════════════════════
  Multi-Agent Assistant  v4.0  |  Powered by Groq
  Agents : Weather | Song | Contact | Product | Research
  Type  'exit'  or  'quit'  to stop
══════════════════════════════════════════════════════════════════
```

---

## Example Output

```
You: weather in hyderabad

══════════════════════════════════════════════════════════════════
  Weather Report
──────────────────────────────────────────────────────────────────
  Weather in Hyderabad, India
    Condition   : Partly cloudy
    Temperature : 32 °C  (feels like 38 °C)
    Humidity    : 61%
    Wind        : 14 km/h
══════════════════════════════════════════════════════════════════

  Latency Breakdown
  ──────────────────────────────────────────────────────────────
  Route selected          : WEATHER
  L1  Query  → Router     :     0.02 ms
  L2  Router → Agent      :     0.00 ms
  L3  Agent  → Response   :   412.33 ms
  L4  End-to-End          :   412.35 ms
  ──────────────────────────────────────────────────────────────
```

---

## Latency Explained

| Stage | Meaning                                           | Expected     |
|-------|---------------------------------------------------|--------------|
| L1    | Time to classify the query (Python keywords)      | < 1 ms       |
| L2    | Time to dispatch to the right function            | < 1 ms       |
| L3    | Actual tool/LLM execution (network call)          | 200–2000 ms  |
| L4    | Total end-to-end time (L1 + L2 + L3)              | 200–2000 ms  |

L1 and L2 are essentially free. All meaningful time is in L3 (network I/O).

---

## Adding More Contacts

In `assistant_agent.py`, find the `CONTACTS` dict and add entries:

```python
CONTACTS: dict[str, str] = {
    "raju":    "1234567890",
    "krishna": "9876543210",
    "priya":   "9988776655",
    "yourname": "0000000000",   # ← add here
}
```

## Adding More Agents / Routes

1. Write a new tool function (like `get_weather`).
2. Add its keywords to a new `_YOUR_KW` set.
3. Add a new `elif` in `python_router()` returning e.g. `"MAPS"`.
4. Add a case in `direct_dispatch()`.
5. Add it to `_ROUTE_TITLES` and `_ROUTER_TESTS`.

---

## Troubleshooting

| Problem                        | Fix                                                  |
|-------------------------------|------------------------------------------------------|
| `ModuleNotFoundError: autogen` | `pip install pyautogen`                              |
| `ModuleNotFoundError: openai`  | `pip install openai`                                 |
| Research gives search links    | GROQ_API_KEY not set — see Step 2                    |
| Weather says network error     | Check internet; wttr.in may be blocked on your net   |
| Browser doesn't open for songs | Run in a desktop terminal, not a headless server     |
