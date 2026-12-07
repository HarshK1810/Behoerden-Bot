import json
import pathlib                          #to work with paths
import time                             #to use timeout functions
from urllib import robotparser          #to extract robots.txt file
from urllib.parse import urlparse       #to split the URL's


import requests
import trafilatura

from sources import SOURCES
 
OUT = pathlib.Path("data/raw")                             #storage folder for downloaded pages 
OUT.mkdir(parents=True, exist_ok=True)                     #making the OUT folder
USER_AGENT = "BehoerdenBot/0.1 (portfolio project)"        #name for the bot it will display when it goes to download the webpages


def allowed(url: str) -> bool:
    """Respect robots.txt."""
    p = urlparse(url)                                                             #splits the link into parts 
    rp = robotparser.RobotFileParser(f"{p.scheme}://{p.netloc}/robots.txt")       #read robots.txt which decides that can our agent download the file
    try:
        rp.read()                                                                 #reads and downloads the robots.txt file
    except Exception:
        return True
    return rp.can_fetch(USER_AGENT, url)


BLOCK_SIGNS = ["verifying your browser", "radware", "access denied", "enable javascript"]

for i, src in enumerate(SOURCES):
    url = src["url"]

    if "file" in src:
        # Page saved by hand from the browser
        html = pathlib.Path(src["file"]).read_text(encoding="utf-8", errors="replace")
    else:
        if not allowed(url):
            print("SKIP (robots.txt):", url)
            continue
        try:
            resp = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=30)
        except requests.RequestException as e:
            print("ERROR:", type(e).__name__, url)
            continue
        finally:
            time.sleep(2)  # be polite, even after an error
        if resp.status_code != 200:
            print("FAILED", resp.status_code, url)
            continue
                # Website didn't say its encoding? Let requests detect it from the content
        if resp.encoding is None or resp.encoding.lower() == "iso-8859-1":
            resp.encoding = resp.apparent_encoding
        html = resp.text

    text = trafilatura.extract(html, output_format="markdown",
                               include_tables=True, include_links=False)
    meta = trafilatura.extract_metadata(html)
    title = meta.title if meta and meta.title else url

    # Don't save bot-check pages or near-empty pages
    check = f"{title} {text or ''}".lower()
    if not text or len(text) < 500 or any(s in check for s in BLOCK_SIGNS):
        print("BLOCKED OR EMPTY:", url)
        continue

    record = {**src, "title": title, "text": text,
              "scraped_at": time.strftime("%Y-%m-%d")}
    (OUT / f"{i:03d}.json").write_text(
        json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"OK  {len(text):>6} chars  {url}")