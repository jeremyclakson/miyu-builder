# -*- coding: utf-8 -*-
"""Incremental REAL data harvester for CI (workflow-friendly).

- Resumes from corpus/state.json (next topic index) and corpus/seen.txt (dedupe).
- Respects a per-run request budget (StackExchange quota without key ~300/day).
- Appends Q->A pairs to corpus/part_<ts>.jsonl so runs accumulate over time.
- Prints a summary; safe to run repeatedly (idempotent).
"""
import argparse
import json
import os
import re
import time

import requests

HERE = os.path.dirname(os.path.abspath(__file__))
CORPUS = os.path.join(HERE, "corpus")
API = "https://api.stackexchange.com/2.3"
UA = {"User-Agent": "kern-research/0.3"}

TOPICS = (
 "python javascript java c++ c# go rust ruby php swift sql mysql postgresql "
 "mongodb redis sqlite html css react angular vue node.js pandas numpy sklearn "
 "pytorch tensorflow linux bash docker kubernetes git nginx regex json api http "
 "rest oauth jwt exception debugging performance concurrency async compiler cmake "
 "gcc algorithm sorting string array file io recursion graph dynamic-programming "
 "typescript kotlin scala haskell elixir django flask spring multithreading socket "
 "memory-leak segmentation-fault null-pointer unit-test pytest unittest jest mocha "
 "webpack babel eslint prettier vite npm yarn pip conda virtualenv ssh tmux vim "
 "emacs powershell batch cron systemd kernel-driver assembly embedded arduino esp32"
).split()


def clean(s):
    s = re.sub(r"<[^>]+>", " ", s or "")
    s = re.sub(r"&[a-z]+;", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def get(path, params, budget):
    if budget["left"] <= 0:
        return {}
    for attempt in range(3):
        try:
            r = requests.get(API + path, params=params, headers=UA, timeout=20)
            r.raise_for_status()
            j = r.json()
            budget["left"] -= 1
            q = j.get("quota_remaining")
            if q is not None:
                budget["quota"] = q
            if "backoff" in j:
                time.sleep(min(j["backoff"], 10))
            return j
        except Exception:
            time.sleep(2 * (attempt + 1))
    return {}


WIKI = "https://en.wikipedia.org/w/api.php"


def wiki_search(topic, k=4):
    try:
        r = requests.get(WIKI, params={"action": "query", "list": "search",
                         "srsearch": topic, "format": "json", "srlimit": k},
                         headers=UA, timeout=20)
        return [it["title"] for it in r.json().get("query", {}).get("search", [])]
    except Exception:
        return []


def wiki_extract(title):
    try:
        r = requests.get(WIKI, params={"action": "query", "prop": "extracts",
                         "explaintext": 1, "exsectionformat": "plain",
                         "titles": title, "format": "json"}, headers=UA, timeout=20)
        pages = r.json().get("query", {}).get("pages", {})
        return " ".join(p.get("extract", "") for p in pages.values())
    except Exception:
        return ""


def chunk_text(text, n=800):
    text = re.sub(r"\s+", " ", text).strip()
    return [text[i:i + n] for i in range(0, len(text), n) if len(text[i:i + n]) > 100]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-req", type=int, default=250)
    ap.add_argument("--outdir", default=CORPUS)
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    state_p = os.path.join(a.outdir, "state.json")
    seen_p = os.path.join(a.outdir, "seen.txt")
    state = json.load(open(state_p)) if os.path.exists(state_p) else {"next_topic": 0}
    seen = set(open(seen_p).read().split()) if os.path.exists(seen_p) else set()

    budget = {"left": a.max_req, "quota": None}
    ts = time.strftime("%Y%m%d_%H%M")
    outp = os.path.join(a.outdir, "part_%s.jsonl" % ts)
    f = open(outp, "w", encoding="utf-8")
    new = 0
    ti = state["next_topic"] % len(TOPICS)
    while budget["left"] > 0:
        topic = TOPICS[ti]
        j = get("/search/advanced", {"order": "desc", "sort": "relevance",
                 "q": topic + " error fix", "site": "stackoverflow",
                 "pagesize": 20, "page": 1, "filter": "withbody"}, budget)
        for it in j.get("items", []):
            if budget["left"] <= 0:
                break
            qid = it.get("question_id")
            if qid in seen:
                continue
            seen.add(qid)
            title = clean(it.get("title", ""))
            if len(title) < 15:
                continue
            aj = get("/questions/%s/answers" % qid, {"order": "desc", "sort": "votes",
                     "site": "stackoverflow", "pagesize": 1, "filter": "withbody"}, budget)
            ans = aj.get("items", [])
            if not ans:
                continue
            answer = clean(ans[0].get("body", ""))[:900]
            if len(answer) < 40:
                continue
            f.write(json.dumps({"domain": "qa", "prompt": "Q: %s\nA:" % title,
                                "response": answer, "source": it.get("link", "")},
                               ensure_ascii=False) + "\n")
            new += 1
        f.flush()
        ti += 1
        if ti >= len(TOPICS):
            ti = 0
            # a full pass over topics: stop this run (next run continues)
            break
        time.sleep(0.3)
    # --- Wikipedia: no quota, big volume of REAL human text ---
    wseen_p = os.path.join(a.outdir, "wiki_seen.txt")
    wseen = set(open(wseen_p).read().split("\n")) if os.path.exists(wseen_p) else set()
    wi = state.get("wiki_topic", 0)
    nwiki = 0
    for _ in range(10):
        topic = TOPICS[wi % len(TOPICS)]
        for title in wiki_search(topic, 4):
            if not title or title in wseen:
                continue
            wseen.add(title)
            text = wiki_extract(title)
            for chunk in chunk_text(text, 800):
                f.write(json.dumps({"domain": "doc", "prompt": "Topic: %s\n" % title,
                                    "response": chunk, "source": "wiki:" + title},
                                   ensure_ascii=False) + "\n")
                nwiki += 1
        wi += 1
        time.sleep(0.2)
    state["wiki_topic"] = wi
    with open(wseen_p, "w") as sf:
        sf.write("\n".join(sorted(wseen)))

    f.close()
    state["next_topic"] = ti
    json.dump(state, open(state_p, "w"))
    with open(seen_p, "w") as sf:
        sf.write("\n".join(str(x) for x in seen))
    print("new pairs: %d | wiki chunks: %d | requests left: %d | api quota: %s | out: %s" %
          (new, nwiki, budget["left"], budget["quota"], os.path.basename(outp)))


if __name__ == "__main__":
    main()
