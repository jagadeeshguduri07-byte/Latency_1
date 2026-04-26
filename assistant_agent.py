
from __future__ import annotations

import json
import logging
import os
import re
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
import warnings
import webbrowser
from typing import Any, cast

warnings.filterwarnings("ignore", message="flaml.automl is not available.*", category=UserWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)

if hasattr(sys.stdout, "reconfigure"):
    cast(Any, sys.stdout).reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    cast(Any, sys.stderr).reconfigure(encoding="utf-8", errors="replace")

import autogen
from openai import APIConnectionError, APIStatusError, OpenAI


# =============================================================================
# LOGGING
# =============================================================================
_LOG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "agent_errors.log")
try:
    open(_LOG_PATH, "a", encoding="utf-8").close()
except OSError:
    _LOG_PATH = os.path.join(tempfile.gettempdir(), "agent_errors.log")

logging.basicConfig(
    filename=_LOG_PATH,
    level=logging.ERROR,
    format="%(asctime)s [%(levelname)s] %(message)s",
)


# =============================================================================
# GROQ KEY -- reads .env file OR environment variable
# =============================================================================
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
ENV_PATH    = os.path.join(PROJECT_DIR, ".env")


def _read_dotenv(name: str) -> str:
    if not os.path.exists(ENV_PATH):
        return ""
    try:
        with open(ENV_PATH, "r", encoding="utf-8") as fh:
            for raw in fh:
                line = raw.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                if k.strip() == name:
                    return v.strip().strip('"').strip("'")
    except OSError as exc:
        logging.error("Cannot read .env: %s", exc)
    return ""


def get_groq_key() -> str:
    return (
        os.environ.get("GROQ_API_KEY", "").strip()
        or _read_dotenv("GROQ_API_KEY")
    )


GROQ_BASE_URL = "https://api.groq.com/openai/v1"
GROQ_MODEL    = "llama3-70b-8192"


def _build_llm_config() -> dict:
    return {
        "config_list": [
            {
                "model":    GROQ_MODEL,
                "api_key":  get_groq_key(),
                "base_url": GROQ_BASE_URL,
            }
        ],
        "temperature": 0.0,
        "timeout":     15,
    }


# =============================================================================
# CONTACTS
# =============================================================================
CONTACTS: dict[str, str] = {
    "raju":    "1234567890",
    "krishna": "9876543210",
    "priya":   "9988776655",
    "arjun":   "8877665544",
}


# =============================================================================
# SMART ROUTER
# =============================================================================
#
# KEY DESIGN PRINCIPLE:
#   "what is laptop"       -> RESEARCH  (asking for info/definition)
#   "buy a laptop"         -> PRODUCT   (shopping intent)
#   "best laptop under 50k"-> PRODUCT   (shopping intent with budget)
#   "play Asim Azhar song" -> SONG
#   "weather in Hyderabad" -> WEATHER
#   "Raju contact number"  -> CONTACT
#
# Shopping intent = buy/price/under/budget/shop/purchase/deal/compare/cheapest
# Definition intent = "what is", "tell me about", "explain", "details of" etc.
# If user says BOTH "what is" AND a product word, RESEARCH wins.
#
# =============================================================================

_WEATHER_KW = {
    "weather", "wheather", "whether", "temperature", "temp", "forecast",
    "humidity", "rain", "rainy", "sunny", "hot", "cold", "wind", "climate",
    "celsius", "fahrenheit", "warm", "cool", "cloud", "storm", "thunder",
    "heat", "drizzle", "snow", "haze", "fog", "degrees",
}

_SONG_KW = {
    "play", "song", "music", "listen", "track", "album", "singer", "tune", "youtube",
}

_CONTACT_KW = {
    "contact", "phone", "mobile", "whatsapp", "reach", "number", "call",
}

# Shopping INTENT words -- these signal the user wants to BUY, not learn
_SHOPPING_INTENT = {
    "buy", "purchase", "shop", "order", "price", "cost", "under", "budget",
    "cheapest", "discount", "deal", "offer", "compare", "flipkart", "amazon",
    "best buy", "recommend me", "suggest me", "which one", "worth buying",
}

# Product CATEGORY words -- only meaningful WITH shopping intent
_PRODUCT_CATEGORY = {
    "laptop", "mobile", "phone", "headphone", "earbuds", "tv", "tablet",
    "camera", "smartwatch", "speaker", "keyboard", "mouse", "monitor",
    "refrigerator", "ac", "washing machine", "iphone", "samsung", "dell",
    "hp", "lenovo", "asus", "acer",
}

# Research intent phrases -- these always go to RESEARCH regardless
_RESEARCH_PHRASES = {
    "what is", "what are", "tell me about", "explain", "details of",
    "how does", "how do", "how is", "who is", "who are", "why is",
    "when is", "where is", "define", "meaning of", "definition",
    "information about", "info about", "give me details",
    "give me information", "describe", "overview of", "about",
}


def python_router(message: str) -> str:
    """
    Smart intent-aware router.
    Checks research phrases first so "what is laptop" -> RESEARCH
    and "buy a laptop" -> PRODUCT correctly.
    """
    msg    = message.lower().strip()
    tokens = set(msg.split())

    # 1. WEATHER -- very clear signal words
    if tokens & _WEATHER_KW:
        return "WEATHER"

    # 2. SONG -- clear action words
    if tokens & _SONG_KW:
        return "SONG"

    # 3. Check research intent BEFORE contact/product
    #    "what is a phone" must go to RESEARCH, not CONTACT
    has_research_phrase = any(phrase in msg for phrase in _RESEARCH_PHRASES)
    if has_research_phrase:
        return "RESEARCH"

    # 4. CONTACT -- lookup request
    if tokens & _CONTACT_KW:
        return "CONTACT"
    if any(n in msg for n in CONTACTS) and tokens & {"number", "phone", "mobile", "contact"}:
        return "CONTACT"

    # 5. PRODUCT -- only if shopping intent AND product category both present
    has_shopping_intent  = bool(tokens & _SHOPPING_INTENT)
    has_product_category = bool(tokens & _PRODUCT_CATEGORY)

    if has_shopping_intent and has_product_category:
        return "PRODUCT"

    # shopping intent alone (e.g. "buy something", "best deals")
    if has_shopping_intent:
        return "PRODUCT"

    return "RESEARCH"


# =============================================================================
# EXTRACTORS  -- fixed to handle names with spaces, articles, etc.
# =============================================================================

def extract_location(message: str) -> str:
    msg = message.lower()
    if " in " in msg:
        return msg.split(" in ", 1)[1].strip()
    for w in ("weather", "wheather", "whether", "temperature", "temp", "forecast"):
        msg = msg.replace(w, "")
    return msg.strip()


def extract_song_artist(message: str) -> tuple[str, str]:
    """
    Properly extract song and artist using word-boundary replacement.
    'play Asim Azhar songs'           -> ('Asim Azhar', 'Unknown')
    'play Tum Hi Ho by Arijit Singh'  -> ('Tum Hi Ho', 'Arijit Singh')
    'play a song by Ed Sheeran'       -> ('', 'Ed Sheeran') -> handled
    """
    msg = message.strip()

    # Remove leading action words using regex (word boundaries)
    msg = re.sub(r'(?i)^\s*(play|listen to|listen|put on|start)\s+', '', msg)

    # Remove trailing noise words
    msg = re.sub(r'(?i)\s+(songs?|tracks?|music|audio)\s*$', '', msg).strip()

    # Split on " by " to separate song from artist
    if re.search(r'(?i)\s+by\s+', msg):
        parts  = re.split(r'(?i)\s+by\s+', msg, maxsplit=1)
        song   = parts[0].strip()
        artist = parts[1].strip()
        # If song is empty (e.g. "play a song by Ed Sheeran"), set song to artist's name
        song_clean = re.sub(r"(?i)^(a|the|some)\s+", "", song).strip()
        if not song_clean or song_clean.lower() in ("song", "track", "music", ""):
            song = artist + " songs"
        else:
            song = song_clean
        return song, artist

    # No artist mentioned -- the whole thing is the song/artist name
    # Remove leading articles: "a", "the", "some"
    msg = re.sub(r'(?i)^(a|the|some)\s+', '', msg).strip()
    return msg, "Unknown"


def extract_name(message: str) -> str:
    msg = message.lower()
    for w in ("contact", "phone", "mobile", "number", "whatsapp", "call", "reach",
              "details", "info", "information"):
        msg = msg.replace(w, "")
    return msg.strip()


# =============================================================================
# TOOL 1 -- WEATHER
# =============================================================================

def get_weather(location: str) -> str:
    if not location or not location.strip():
        return "Error: Please provide a city name."
    location = location.strip()
    try:
        url = f"https://wttr.in/{urllib.parse.quote(location)}?format=j1"
        req = urllib.request.Request(url, headers={"User-Agent": "AgentBot/5.0"})
        with urllib.request.urlopen(req, timeout=8) as res:
            data = json.loads(res.read().decode("utf-8", errors="replace"))

        c       = data["current_condition"][0]
        a       = data["nearest_area"][0]
        city    = a["areaName"][0]["value"]
        country = a["country"][0]["value"]

        return (
            f"Weather in {city}, {country}\n"
            f"  Condition   : {c['weatherDesc'][0]['value']}\n"
            f"  Temperature : {c['temp_C']} C  (feels like {c['FeelsLikeC']} C)\n"
            f"  Humidity    : {c['humidity']}%\n"
            f"  Wind        : {c['windspeedKmph']} km/h"
        )
    except urllib.error.URLError as exc:
        logging.error("Weather URLError '%s': %s", location, exc)
        return f"Network error for '{location}'. Check your internet connection."
    except (json.JSONDecodeError, KeyError) as exc:
        logging.error("Weather parse error '%s': %s", location, exc)
        return f"Unexpected response for '{location}'. Try a nearby major city."
    except Exception as exc:
        logging.error("Weather unknown '%s': %s", location, exc)
        return f"Could not get weather for '{location}': {exc}"


# =============================================================================
# TOOL 2 -- SONG / YOUTUBE
# =============================================================================

def play_song(song_name: str, artist: str = "Unknown") -> str:
    if not song_name or not song_name.strip():
        return "Error: Please provide a song name."
    song_name = song_name.strip()
    artist    = (artist or "Unknown").strip()

    if artist.lower() in ("unknown", "n/a", "none", ""):
        query = f"{song_name} official audio"
    else:
        query = f"{song_name} {artist} official audio"

    yt_url = (
        "https://www.youtube.com/results?search_query="
        + urllib.parse.quote(query)
    )
    opened = False
    try:
        opened = webbrowser.open(yt_url)
    except Exception as exc:
        logging.error("Browser open failed: %s", exc)

    status = "YouTube opened in your browser!" if opened else "Could not auto-open browser. Use the link."
    return (
        f"Song   : {song_name}\n"
        f"Artist : {artist}\n"
        f"Link   : {yt_url}\n"
        f"Status : {status}"
    )


# =============================================================================
# TOOL 3 -- CONTACT LOOKUP
# =============================================================================

def get_contact(name: str) -> str:
    if not name or not name.strip():
        return "Error: Please provide a name."
    key = name.strip().lower()
    if key in CONTACTS:
        return f"{key.title()}'s number: {CONTACTS[key]}"
    partial = {k: v for k, v in CONTACTS.items() if key in k}
    if partial:
        lines = "\n".join(f"  {k.title()}: {v}" for k, v in partial.items())
        return f"Matches for '{name}':\n{lines}"
    return (
        f"'{name}' not found in contacts.\n"
        f"Available: {', '.join(k.title() for k in CONTACTS)}"
    )


# =============================================================================
# TOOL 4 -- PRODUCT SEARCH
# =============================================================================

def _shopping_links(query: str) -> str:
    q = urllib.parse.quote_plus(query.strip())
    return (
        f"  Google       : https://www.google.com/search?q={q}\n"
        f"  Google Shop  : https://www.google.com/search?tbm=shop&q={q}\n"
        f"  Amazon India : https://www.amazon.in/s?k={q}\n"
        f"  Flipkart     : https://www.flipkart.com/search?q={q}"
    )


def find_product(query: str) -> str:
    if not query or not query.strip():
        return "Error: Please provide a product to search."
    q      = query.strip()
    fk_url = f"https://www.flipkart.com/search?q={urllib.parse.quote_plus(q)}"
    opened = False
    try:
        opened = webbrowser.open(fk_url)
    except Exception as exc:
        logging.error("Flipkart open failed: %s", exc)

    status = "Flipkart opened in your browser!" if opened else "Could not auto-open. Use links below."
    return (
        f"Product : {q}\n"
        f"Status  : {status}\n\n"
        f"Shopping links:\n{_shopping_links(q)}\n\n"
        f"Buying tips:\n"
        f"  - Compare at least 3 models before deciding\n"
        f"  - Check processor, RAM, display quality, and warranty\n"
        f"  - Prefer sellers with 1000+ ratings"
    )


# =============================================================================
# TOOL 5 -- RESEARCH  (Groq LLM + DuckDuckGo fallback)
# =============================================================================

def _ddg_search(query: str, max_results: int = 3) -> str:
    """DuckDuckGo HTML scrape -- no API key required."""
    try:
        q   = urllib.parse.quote_plus(query)
        url = f"https://html.duckduckgo.com/html/?q={q}"
        req = urllib.request.Request(
            url,
            headers={
                "User-Agent": (
                    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) "
                    "Chrome/120.0.0.0 Safari/537.36"
                ),
                "Accept-Language": "en-US,en;q=0.9",
            },
        )
        with urllib.request.urlopen(req, timeout=8) as res:
            html = res.read().decode("utf-8", errors="replace")

        snippets: list[str] = []
        marker = 'class="result__snippet"'
        pos    = 0
        while len(snippets) < max_results:
            start = html.find(marker, pos)
            if start == -1:
                break
            tag_end = html.find(">", start) + 1
            close   = html.find("</a>", tag_end)
            if close == -1:
                break
            raw = html[tag_end:close]
            clean, inside = "", False
            for ch in raw:
                if ch == "<":
                    inside = True
                elif ch == ">":
                    inside = False
                elif not inside:
                    clean += ch
            clean = (
                clean
                .replace("&amp;", "&")
                .replace("&#x27;", "'")
                .replace("&quot;", '"')
                .strip()
            )
            if clean:
                snippets.append(clean)
            pos = close + 1

        return " | ".join(snippets)
    except Exception as exc:
        logging.error("DDG search failed: %s", exc)
        return ""


def ask_researcher(question: str) -> str:
    """
    1. Try Groq LLM first (fast, smart AI answer).
    2. If key missing/invalid -> DuckDuckGo web snippets fallback.
    3. Always show search links.
    """
    if not question or not question.strip():
        return "Error: Please provide a question."

    question = question.strip()
    key      = get_groq_key()

    # ---- Groq LLM -----------------------------------------------------------
    if key:
        try:
            client = OpenAI(api_key=key, base_url=GROQ_BASE_URL)
            resp   = client.chat.completions.create(
                model=GROQ_MODEL,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are a helpful AI assistant. "
                            "Answer in 3-4 clear, beginner-friendly sentences. "
                            "Use simple language. Give one real-world example when helpful."
                        ),
                    },
                    {"role": "user", "content": question},
                ],
                temperature=0.0,
                timeout=15,
            )
            answer = (resp.choices[0].message.content or "").strip()
            if answer:
                return f"{answer}\n\n[Source: Groq AI / {GROQ_MODEL}]"

        except APIStatusError as exc:
            logging.error("Groq %s: %s", exc.status_code, exc.message)
            if exc.status_code == 401:
                print(
                    "\n  [!] Groq key rejected (401)."
                    "\n      Go to https://console.groq.com -> API Keys"
                    "\n      Copy a valid key to your .env file.\n"
                )
            else:
                print(f"\n  [!] Groq HTTP {exc.status_code}. Using web fallback.\n")

        except APIConnectionError:
            print("\n  [!] Cannot reach Groq. Using web fallback.\n")

        except Exception as exc:
            logging.error("Groq unknown: %s", exc, exc_info=True)
            print(f"\n  [!] Groq error: {exc}. Using web fallback.\n")
    else:
        print(
            "\n  [!] GROQ_API_KEY not found in .env"
            "\n      Get free key: https://console.groq.com\n"
        )

    # ---- DuckDuckGo fallback ------------------------------------------------
    print("  [*] Searching web for an answer...")
    snippets = _ddg_search(question)

    if snippets:
        return (
            f"[Web Search Result -- Groq unavailable]\n\n"
            f"{snippets}\n\n"
            f"Search for more:\n{_shopping_links(question)}"
        )
    return (
        f"Could not get an answer right now.\n\n"
        f"Try searching:\n{_shopping_links(question)}"
    )


# =============================================================================
# AUTOGEN TOOL SCHEMAS
# =============================================================================
_WEATHER_TOOL = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get live weather for a city",
        "parameters": {
            "type": "object",
            "properties": {"location": {"type": "string"}},
            "required": ["location"],
        },
    },
}
_SONG_TOOL = {
    "type": "function",
    "function": {
        "name": "play_song",
        "description": "Open YouTube search for a song",
        "parameters": {
            "type": "object",
            "properties": {
                "song_name": {"type": "string"},
                "artist":    {"type": "string"},
            },
            "required": ["song_name", "artist"],
        },
    },
}
_CONTACT_TOOL = {
    "type": "function",
    "function": {
        "name": "get_contact",
        "description": "Look up a person's phone number",
        "parameters": {
            "type": "object",
            "properties": {"name": {"type": "string"}},
            "required": ["name"],
        },
    },
}
_PRODUCT_TOOL = {
    "type": "function",
    "function": {
        "name": "find_product",
        "description": "Search for products on Flipkart and Amazon",
        "parameters": {
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
        },
    },
}


# =============================================================================
# AUTOGEN AGENTS
# =============================================================================
_END       = "TERMINATE"
LLM_CONFIG = _build_llm_config()

weather_agent = autogen.AssistantAgent(
    name="WeatherAgent",
    system_message=(
        "You are a weather expert. Extract the city name and call get_weather immediately. "
        f"Show the result. End with '{_END}'."
    ),
    llm_config={**LLM_CONFIG, "tools": [_WEATHER_TOOL]},
)
song_agent = autogen.AssistantAgent(
    name="SongAgent",
    system_message=(
        "You handle music. Extract song and artist (default 'Unknown'). "
        f"Call play_song immediately. Show result. End with '{_END}'."
    ),
    llm_config={**LLM_CONFIG, "tools": [_SONG_TOOL]},
)
contact_agent = autogen.AssistantAgent(
    name="ContactAgent",
    system_message=(
        "You handle contacts. Extract the name, call get_contact. "
        f"Show result. End with '{_END}'."
    ),
    llm_config={**LLM_CONFIG, "tools": [_CONTACT_TOOL]},
)
product_agent = autogen.AssistantAgent(
    name="ProductAgent",
    system_message=(
        "You help find products. Extract query, call find_product. "
        f"Show results and tips. End with '{_END}'."
    ),
    llm_config={**LLM_CONFIG, "tools": [_PRODUCT_TOOL]},
)
research_agent = autogen.AssistantAgent(
    name="ResearchAgent",
    system_message=(
        "Answer questions in 3-4 beginner-friendly sentences with one real-world example. "
        f"End with '{_END}'."
    ),
    llm_config=LLM_CONFIG,
)

tool_executor = autogen.UserProxyAgent(
    name="ToolExecutor",
    human_input_mode="NEVER",
    max_consecutive_auto_reply=10,
    is_termination_msg=lambda m: _END in (m.get("content") or ""),
    code_execution_config=False,
)
tool_executor.register_function(
    function_map={
        "get_weather":  get_weather,
        "play_song":    play_song,
        "get_contact":  get_contact,
        "find_product": find_product,
    }
)

human_proxy = autogen.UserProxyAgent(
    name="Human",
    human_input_mode="ALWAYS",
    max_consecutive_auto_reply=0,
    is_termination_msg=lambda m: _END in (m.get("content") or ""),
    code_execution_config=False,
)

ROUTE_TO_AGENT: dict[str, autogen.Agent] = {
    "WEATHER":  weather_agent,
    "SONG":     song_agent,
    "CONTACT":  contact_agent,
    "PRODUCT":  product_agent,
    "RESEARCH": research_agent,
}


# =============================================================================
# SPEAKER SELECTION
# =============================================================================

def custom_speaker_selection(
    last_speaker: autogen.Agent,
    groupchat:    autogen.GroupChat,
) -> autogen.Agent:
    messages = groupchat.messages

    if last_speaker.name == "Human":
        last_msg = (messages[-1].get("content") or "").strip()
        route    = python_router(last_msg)
        print(f"  [Router] -> {route}")
        return ROUTE_TO_AGENT[route]

    if messages and messages[-1].get("tool_calls"):
        return tool_executor

    if last_speaker.name == "ToolExecutor":
        agent_map = {a.name: a for a in groupchat.agents}
        for msg in reversed(messages[:-1]):
            if msg.get("tool_calls") and msg.get("name") in agent_map:
                return agent_map[msg["name"]]
        return research_agent

    return human_proxy


group_chat = autogen.GroupChat(
    agents=[
        human_proxy,
        weather_agent, song_agent, contact_agent, product_agent, research_agent,
        tool_executor,
    ],
    messages=[],
    max_round=50,
    speaker_selection_method=custom_speaker_selection,
)
manager = autogen.GroupChatManager(groupchat=group_chat, llm_config=LLM_CONFIG)


# =============================================================================
# DISPLAY HELPERS
# =============================================================================
W = 66


def _box(title: str, body: str) -> None:
    print("\n" + "=" * W)
    print(f"  {title}")
    print("-" * W)
    print(body.strip())
    print("=" * W)


def _latency_table(route: str, l1: float, l2: float, l3: float, l4: float) -> None:
    """
    All values are in SECONDS with 4 decimal places.
    l1 = query  -> router   (s)
    l2 = router -> agent    (s)
    l3 = agent  -> result   (s)
    l4 = end-to-end         (s)
    """
    print("\n  Latency Breakdown  (in seconds)")
    print("  " + "-" * 52)
    print(f"  Route selected        : {route}")
    print(f"  L1  Query  -> Router  : {l1:.6f} s   (keyword match)")
    print(f"  L2  Router -> Agent   : {l2:.6f} s   (dispatch)")
    print(f"  L3  Agent  -> Result  : {l3:.6f} s   (tool / LLM call)")
    print(f"  L4  End-to-End        : {l4:.6f} s   (total)")
    print("  " + "-" * 52 + "\n")


# =============================================================================
# DIRECT DISPATCH
# =============================================================================

def direct_dispatch(route: str, message: str) -> str:
    if route == "WEATHER":
        return get_weather(extract_location(message))
    if route == "SONG":
        song, artist = extract_song_artist(message)
        return play_song(song, artist)
    if route == "CONTACT":
        return get_contact(extract_name(message))
    if route == "PRODUCT":
        return find_product(message)
    return ask_researcher(message)


# =============================================================================
# SELF-TESTS
# =============================================================================
_TESTS: list[tuple[str, str]] = [
    # WEATHER
    ("weather in Hyderabad",              "WEATHER"),
    ("wheather in Delhi",                 "WEATHER"),
    ("temperature in Mumbai",             "WEATHER"),
    # SONG
    ("play Believer by Imagine Dragons",  "SONG"),
    ("play a song",                       "SONG"),
    ("play Asim Azhar songs",             "SONG"),
    # CONTACT
    ("Raju contact number",               "CONTACT"),
    ("Krishna phone",                     "CONTACT"),
    # PRODUCT  -- must have shopping INTENT
    ("best laptop under 50000",           "PRODUCT"),
    ("buy headphones",                    "PRODUCT"),
    ("buy a laptop",                      "PRODUCT"),
    # RESEARCH -- "what is" always -> RESEARCH even with product words
    ("what is machine learning",          "RESEARCH"),
    ("what is laptop",                    "RESEARCH"),
    ("what is a phone",                   "RESEARCH"),
    ("explain quantum computing",         "RESEARCH"),
    ("tell me about Reliance Jio",        "RESEARCH"),
    ("details of samsung",                "RESEARCH"),
]

# Song extraction tests
_SONG_TESTS: list[tuple[str, str, str]] = [
    ("play Asim Azhar songs",            "Asim Azhar",       "Unknown"),
    ("play Tum Hi Ho by Arijit Singh",   "Tum Hi Ho",        "Arijit Singh"),
    ("play Levitating by Dua Lipa",      "Levitating",       "Dua Lipa"),
    ("play a song by Ed Sheeran",        "Ed Sheeran songs", "Ed Sheeran"),
    ("play Shape of You",                "Shape of You",     "Unknown"),
]


def run_self_tests() -> None:
    print("\n  Running router tests...")
    failures = []
    for msg, expected in _TESTS:
        got = python_router(msg)
        if got != expected:
            failures.append((msg, expected, got))

    if failures:
        print("\n  [ROUTER TEST FAILURES]")
        for msg, exp, got in failures:
            print(f"    FAIL  '{msg}'")
            print(f"          expected={exp}  got={got}")
        raise RuntimeError(f"{len(failures)} router test(s) failed.")

    print(f"  Router tests   : PASSED ({len(_TESTS)} cases)")

    print("  Running song extractor tests...")
    song_failures = []
    for msg, exp_song, exp_artist in _SONG_TESTS:
        got_song, got_artist = extract_song_artist(msg)
        if got_song != exp_song or got_artist != exp_artist:
            song_failures.append((msg, exp_song, exp_artist, got_song, got_artist))

    if song_failures:
        print("\n  [SONG EXTRACTOR FAILURES]")
        for msg, es, ea, gs, ga in song_failures:
            print(f"    FAIL  '{msg}'")
            print(f"          expected song='{es}' artist='{ea}'")
            print(f"          got     song='{gs}' artist='{ga}'")
        raise RuntimeError(f"{len(song_failures)} song test(s) failed.")

    print(f"  Song extractor : PASSED ({len(_SONG_TESTS)} cases)")


# =============================================================================
# ENVIRONMENT VALIDATION
# =============================================================================

def validate_env() -> None:
    key = get_groq_key()
    print()
    if not key:
        print("  [!] GROQ_API_KEY NOT FOUND")
        print(f"      Expected: {ENV_PATH}")
        print("      Add line: GROQ_API_KEY=gsk_xxxxxxxxxxxxxxxxxxxxxxxxxx")
        print("      Free key: https://console.groq.com")
        print("      Research will use web-search fallback until key is set.\n")
        return

    if not key.startswith("gsk_"):
        print("  [!] WARNING: Key does not start with gsk_ -- may be invalid.")
        print(f"      Preview: {key[:10]}...  length={len(key)}")
        print("      Get valid key: https://console.groq.com\n")
        return

    print(f"  Groq key : OK  (prefix={key[:10]}...  length={len(key)})")
    print(f"  Model    : {GROQ_MODEL}")
    print(f"  .env     : {ENV_PATH}\n")


# =============================================================================
# MAIN LOOP
# =============================================================================
_TITLES = {
    "WEATHER":  "Weather Report",
    "SONG":     "Song",
    "CONTACT":  "Contact",
    "PRODUCT":  "Product Search",
    "RESEARCH": "Research Answer",
}


def main() -> None:
    validate_env()
    run_self_tests()

    print("\n" + "=" * W)
    print("  Multi-Agent Assistant  v5.0  |  Powered by Groq")
    print("  Agents: Weather | Song | Contact | Product | Research")
    print("  Type  'exit'  to stop")
    print("=" * W)
    print("  Try:  weather in Hyderabad")
    print("  Try:  play Levitating by Dua Lipa")
    print("  Try:  play Asim Azhar songs")
    print("  Try:  Raju contact number")
    print("  Try:  buy laptop under 60000       <- PRODUCT")
    print("  Try:  what is laptop               <- RESEARCH (not product!)")
    print("  Try:  what is machine learning")
    print("  Try:  tell me about Reliance Jio")
    print("=" * W + "\n")

    while True:
        try:
            user_input = input("You: ").strip()
            if not user_input:
                continue
            if user_input.lower() in ("exit", "quit", "q", "terminate"):
                print("\n  Goodbye!\n")
                break

            # L1 -- routing (seconds)
            t_start = time.perf_counter()
            t0      = t_start
            route   = python_router(user_input)
            l1_s    = time.perf_counter() - t0

            # L2 -- dispatch setup (seconds, essentially 0)
            t1   = time.perf_counter()
            l2_s = time.perf_counter() - t1

            # L3 -- tool / LLM execution (seconds)
            t2     = time.perf_counter()
            result = direct_dispatch(route, user_input)
            l3_s   = time.perf_counter() - t2

            # L4 -- end-to-end (seconds)
            l4_s = time.perf_counter() - t_start

            _box(_TITLES.get(route, "Result"), result)
            _latency_table(route, l1_s, l2_s, l3_s, l4_s)

        except KeyboardInterrupt:
            print("\n\n  Stopped. Bye!")
            break
        except Exception as exc:
            logging.error("Main loop error: %s", exc, exc_info=True)
            print(f"\n  Unexpected error: {exc}")
            print(f"  Details: {_LOG_PATH}\n")

    print("=" * W)
    print("  Session ended. Goodbye!")
    print("=" * W + "\n")


if __name__ == "__main__":
    main()
