"""
Run this once to fix the song extractor bug in assistant_agent.py
Usage: python fix_song.py
"""
import re

with open('assistant_agent.py', 'r', encoding='utf-8') as f:
    content = f.read()

# Find and fix the broken song extraction logic
old = '        if not song or song.lower() in ("a", "the", "some"):\n            song = artist + " songs"\n        return song, artist'

new = '''        song_clean = re.sub(r"(?i)^(a|the|some)\\s+", "", song).strip()
        if not song_clean or song_clean.lower() in ("song", "track", "music", ""):
            song = artist + " songs"
        else:
            song = song_clean
        return song, artist'''

if old in content:
    content = content.replace(old, new)
    with open('assistant_agent.py', 'w', encoding='utf-8') as f:
        f.write(content)
    print("SUCCESS - Song extractor fixed!")
    print("Now run: python assistant_agent.py")
else:
    # Show what is actually there so we can debug
    idx = content.find('song.lower() in')
    if idx == -1:
        idx = content.find('return song, artist')
    print("Pattern not found. Showing relevant section:")
    print(repr(content[max(0,idx-100):idx+150]))
