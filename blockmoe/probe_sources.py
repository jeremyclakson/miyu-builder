# -*- coding: utf-8 -*-
"""Quick HEAD probe of candidate free public corpora."""
import requests

URLS = [
 ("fineweb_hf", "https://huggingface.co/datasets/HuggingFaceFW/fineweb/resolve/main/data/CC-MAIN-2024-10/000_00000.parquet"),
 ("c4_hf", "https://huggingface.co/datasets/allenai/c4/resolve/main/en/c4-train.00000-of-01024.json.gz"),
 ("github_code_hf", "https://huggingface.co/datasets/codeparrot/github-code/resolve/main/data/train-00000-of-00010.tar"),
 ("the_stack_hf", "https://huggingface.co/datasets/bigcode/the-stack/resolve/main/data/python/train-00000-of-00028.tar"),
 ("arxiv_api", "https://export.arxiv.org/api/query?search_query=all:physics&max_results=1"),
 ("pubmed_ftp", "https://ftp.ncbi.nlm.nih.gov/pubmed/"),
 ("s2orc_hf", "https://huggingface.co/datasets/allenai/s2orc/resolve/main/README.md"),
 ("wanjuan_hf", "https://huggingface.co/datasets/WanJuan/WanJuan-CC/resolve/main/README.md"),
 ("skypile_hf", "https://huggingface.co/datasets/Skywork/SkyPile-150B/resolve/main/README.md"),
 ("wudao_hf", "https://huggingface.co/datasets/BAAI/WuDao-180B-Pretrained/resolve/main/README.md"),
 ("commoncrawl", "https://data.commoncrawl.org/crawl-data/CC-MAIN-2026-30/warc.paths.gz"),
 ("wikipedia", "https://dumps.wikimedia.org/enwiki/latest/enwiki-latest-pages-articles.xml.bz2"),
]
for name, u in URLS:
    try:
        r = requests.head(u, allow_redirects=True, timeout=10,
                          headers={"User-Agent": "KernResearch/1.0"})
        print("%-16s %s %s" % (name, r.status_code, r.headers.get("Content-Length", "?")[:12]), flush=True)
    except Exception as e:
        print("%-16s ERR %s" % (name, str(e)[:55]), flush=True)
