import json
import pathlib
import re                  #used to recognise heading lines in Python

RAW = pathlib.Path("data/raw")                      #text downloaded from webpages
OUT = pathlib.Path("data/chunks.jsonl")             #where the chunks will be saved        
MAX_CHARS = 1500   # roughly 300-400 tokens
OVERLAP = 1        # paragraphs repeated between neighbouring chunks
JUNK = ["javascript", "cookie-einstellungen", "cookie settings"]  # paragraphs to drop

def sections(markdown: str):                            #this splits different sections of the page according to their headings
    """Split on markdown headings -> (heading, body) pairs."""
    heading, buf = "", []                               #holds the heading of the current section which is being processed and "buf" collects the lines of the current section
    for line in markdown.splitlines():                  #checks whether the line is a heading 
        if re.match(r"^#{1,4} ", line):
            if buf:
                yield heading, "\n".join(buf)           #when an heading is found, it finishes the previous section and it is handed out with yield. Then it starts a new section with newly found heading
            heading, buf = line.lstrip("# ").strip(), []   #all the lines before new heading is stripped out so it starts new section with the new heading
        else:
            buf.append(line)
    if buf:
        yield heading, "\n".join(buf)


def paragraphs(body: str):
    """Paragraphs without junk; very long ones are cut at line or sentence ends."""
    for p in body.split("\n\n"):                         #splits the section at blank spaces where paragraph ends
        p = p.strip()
        if not p or any(j in p.lower() for j in JUNK):     #throws away empty or junk paragraphs
            continue
        if len(p) <= MAX_CHARS:            #checks if the length of characters is less than MAX_CHARS   
            yield p
            continue
        # Too long paragraph (often a table or list): cut at line breaks, or sentence ends
        parts = p.split("\n") if "\n" in p else re.split(r"(?<=[.!?])\s+", p)
        piece = ""
        for part in parts:
            if piece and len(piece) + len(part) + 1 > MAX_CHARS:          #this checks if I add this paragraph in ongoing section, will the chunk be longer than MAX_CHARS
                yield piece
                piece = ""
            piece = f"{piece}\n{part}" if piece else part
        if piece:
            yield piece


def split(body: str):
    """Group paragraphs into chunks of at most MAX_CHARS, with overlap."""
    chunk = []
    for p in paragraphs(body):
        if chunk and len("\n\n".join(chunk + [p])) > MAX_CHARS:
            yield "\n\n".join(chunk)
            # Keep the last paragraph as overlap, unless it is very long
            chunk = [x for x in chunk[-OVERLAP:] if len(x) < MAX_CHARS // 3] if OVERLAP else []
        chunk.append(p)
    if chunk:
        yield "\n\n".join(chunk)


n = skipped = 0                                         #skips duplicates
seen = set()                                            #collection that remembers every chunk text written so far
with OUT.open("w", encoding="utf-8") as f:              #opens output file for writing the chunks           
    for path in sorted(RAW.glob("*.json")):             #finds every JSON file in data/raw and processes it order
        doc = json.loads(path.read_text(encoding="utf-8"))
        for heading, body in sections(doc["text"]):
            for piece in split(body):
                if len(piece) < 80:   # skip tiny fragments
                    continue
                if piece in seen:     # same box repeated on several pages
                    skipped += 1
                    continue
                seen.add(piece)
                header = f"{doc['title']} > {heading}" if heading else doc["title"]
                f.write(json.dumps({
                    "id": f"{path.stem}-{n}", "text": f"{header}\n\n{piece}",
                    "url": doc["url"], "title": doc["title"],
                    "topic": doc["topic"], "lang": doc["lang"],
                }, ensure_ascii=False) + "\n")
                n += 1
print(f"Wrote {n} chunks to {OUT} (skipped {skipped} duplicates)")


# def split(body: str):                #cuts a long section into chunks
#     """Group paragraphs into chunks of at most MAX_CHARS, with overlap."""
#     paras = [p.strip() for p in body.split("\n\n") if p.strip()]                  #splits the section at blank spaces where paragraph ends
#     chunk = []
#     for p in paras:
#         if chunk and len("\n\n".join(chunk + [p])) > MAX_CHARS:               #this checks if I add this paragraph in ongoing section, will the chunk be longer than MAX_CHARS
#             yield "\n\n".join(chunk)
#             chunk = chunk[-OVERLAP:] if OVERLAP else []
#         chunk.append(p)
#     if chunk:                                                                 #makes sure that empty chunk is never handed out
#         yield "\n\n".join(chunk)


# n = 0            #counts the chunks, so every chunk gets a unique number
# with OUT.open("w", encoding="utf-8") as f:                #opens output file for writing the chunks           
#     for path in sorted(RAW.glob("*.json")):               #finds every JSON file in data/raw and processes it order
#         doc = json.loads(path.read_text(encoding="utf-8"))
#         for heading, body in sections(doc["text"]):
#             for piece in split(body):
#                 if len(piece) < 80:   # skip tiny fragments
#                     continue
#                 # A short header gives every chunk its context
#                 header = f"{doc['title']} > {heading}" if heading else doc["title"]
#                 f.write(json.dumps({                        
#                     "id": f"{path.stem}-{n}", "text": f"{header}\n\n{piece}",
#                     "url": doc["url"], "title": doc["title"],
#                     "topic": doc["topic"], "lang": doc["lang"],
#                 }, ensure_ascii=False) + "\n")
#                 n += 1
# print(f"Wrote {n} chunks to {OUT}")