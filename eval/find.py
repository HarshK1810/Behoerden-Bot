import json
import sys

word = " ".join(sys.argv[1:]).lower()
found = 0
for line in open("data/chunks.jsonl", encoding="utf-8"):
    c = json.loads(line)
    text = c["text"].lower()
    if word in text:
        found += 1
        i = text.index(word)
        print(f"{c['id']:<10} {c['url']}")
        print("   ...", c["text"][max(0, i - 80):i + 120].replace("\n", " "), "...\n")
print(f"{found} chunks contain '{word}'")