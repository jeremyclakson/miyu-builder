# -*- coding: utf-8 -*-
"""Kern local service (OpenAI-compatible), deployable on OpenI.

OpenI does not expose custom ports: bind OPENI_SELF_PORT and let the platform
forward it. Logs are only returned after the task terminates, so keep the
service quiet and write a log file if needed.

Env:
  KERN_CKPT       path to the BlockMoE checkpoint (required for real use)
  OPENI_SELF_PORT port to bind (default 8082)
"""
import os
import sys

from fastapi import FastAPI
from pydantic import BaseModel

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
app = FastAPI(title="Kern local server")
_STATE = {}


def get_model():
    if "m" not in _STATE:
        from eval_suite import load_model
        ck = os.environ.get("KERN_CKPT")
        if not ck:
            raise RuntimeError("KERN_CKPT not set")
        _STATE["m"] = load_model(ck)
    return _STATE["m"]


class Gen(BaseModel):
    prompt: str
    max_new: int = 64


class Msg(BaseModel):
    role: str
    content: str


class Chat(BaseModel):
    model: str = "kern"
    messages: list
    max_tokens: int = 64


@app.get("/")
def root():
    return {"service": "kern", "ok": True, "port": os.environ.get("OPENI_SELF_PORT", "")}


@app.get("/health")
def health():
    return {"ok": True, "ckpt": os.environ.get("KERN_CKPT", ""), "device": "cpu"}


@app.post("/generate")
def generate(req: Gen):
    from eval_suite import generate as gen
    m, _ = get_model()
    return {"text": gen(m, req.prompt, req.max_new)}


@app.post("/v1/chat/completions")
def chat(c: Chat):
    from eval_suite import generate as gen
    prompt = "\n".join(m.get("content", "") if isinstance(m, dict) else m.content for m in c.messages)
    m, _ = get_model()
    text = gen(m, prompt, c.max_tokens)
    return {"id": "kern-1", "object": "chat.completion", "model": c.model,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": text},
                         "finish_reason": "stop"}]}


if __name__ == "__main__":
    import uvicorn
    port = int(os.getenv("OPENI_SELF_PORT") or os.getenv("PORT") or "8082")
    print("kern serve starting on 0.0.0.0:%d" % port, flush=True)
    uvicorn.run(app, host="0.0.0.0", port=port, log_level="info")
