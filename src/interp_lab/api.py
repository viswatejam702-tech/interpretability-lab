"""
Live FastAPI Web Service & Interactive UI for Mechanistic Interpretability Lab.
"""

from __future__ import annotations

import json
import os
import threading
from functools import lru_cache
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from .instrumentation import HookedTransformerWrapper
from .interventions import run_activation_patching, run_steering_with_controls

os.environ.setdefault("HF_HOME", "/tmp/hf_cache")

ROOT_DIR = Path(__file__).resolve().parents[2]
_MODEL_LOCK = threading.Semaphore(1)
app = FastAPI(title="Mechanistic Interpretability Lab API", version="0.1.0")


class TextRequest(BaseModel):
    text: str = Field(
        default="Clinical verdict: The patient safety check passed.",
        min_length=1,
        max_length=512,
    )


@lru_cache(maxsize=1)
def _get_wrapper(model_name: str = "sshleifer/tiny-gpt2") -> HookedTransformerWrapper:
    return HookedTransformerWrapper(model_name_or_path=model_name)


@app.get("/health")
def health() -> dict[str, Any]:
    return {"status": "ok", "service": "interpretability-lab", "version": "0.1.0"}


@app.get("/study/latest")
def latest_study() -> dict[str, Any]:
    json_path = ROOT_DIR / "experiments" / "mech_interp_results.json"
    rep_path = ROOT_DIR / "reports" / "INTERPRETABILITY_REPORT.md"
    if not json_path.exists():
        raise HTTPException(status_code=404, detail="Persisted mech_interp_results.json not found")
    return {
        "results": json.loads(json_path.read_text(encoding="utf-8")),
        "report_markdown": rep_path.read_text(encoding="utf-8") if rep_path.exists() else None,
    }


@app.post("/analyze/invariance")
def live_invariance(req: TextRequest) -> dict[str, Any]:
    if not _MODEL_LOCK.acquire(blocking=False):
        raise HTTPException(status_code=429, detail="Analysis running; retry shortly")
    try:
        wrapper = _get_wrapper()
        return {
            "architecture": wrapper.summarize_architecture().model_dump(),
            "invariance": wrapper.verify_hook_invariance(req.text),
        }
    finally:
        _MODEL_LOCK.release()


@app.post("/analyze/patching")
def live_patching() -> dict[str, Any]:
    if not _MODEL_LOCK.acquire(blocking=False):
        raise HTTPException(status_code=429, detail="Analysis running; retry shortly")
    try:
        wrapper = _get_wrapper()
        return {
            "patching": [p.model_dump() for p in run_activation_patching(wrapper)],
            "steering_controls": run_steering_with_controls(wrapper).model_dump(),
        }
    finally:
        _MODEL_LOCK.release()


@app.get("/")
def dashboard() -> HTMLResponse:
    html = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>Mechanistic Interpretability Lab</title>
<style>
body{background:#050505;color:#F5F5F5;font-family:Inter,system-ui,sans-serif;margin:0;padding:32px}
.card{background:#0B0B0C;border:1px solid #222;border-radius:12px;padding:20px;margin-bottom:20px}
.accent{color:#FF6A00} button{background:#FF6A00;color:#050505;border:none;padding:10px 16px;border-radius:8px;font-weight:700;cursor:pointer;margin:4px}
input{background:#171717;color:#F5F5F5;border:1px solid #333;padding:9px 12px;border-radius:8px;width:360px}
pre{background:#171717;padding:14px;border-radius:8px;overflow:auto;color:#C9CDD2;font-size:13px;max-height:540px}
</style></head><body>
<h1>Mechanistic <span class="accent">Interpretability Lab</span></h1>
<p style="color:#929292">Transformer hook invariance, linear probes, activation patching, steering negative controls &amp; Sparse Autoencoders.</p>
<div class="card">
  <input id="txt" value="Clinical verdict: The patient safety check passed." />
  <button onclick="callApi('/analyze/invariance','POST',{text:document.getElementById('txt').value})">Verify Hook Invariance</button>
  <button onclick="callApi('/analyze/patching','POST')">Run Live Causal Patching &amp; Steering Controls</button>
  <button onclick="callApi('/study/latest','GET')">Load Full Study + SAE Report</button>
  <a href="/docs" style="color:#FF7A1A;margin-left:10px">API Docs &rarr;</a>
</div>
<div class="card"><pre id="out">Loading persisted experiment report...</pre></div>
<script>
async function callApi(url,method,body){
  document.getElementById('out').textContent='Running live computation...';
  const opts={method,headers:{'Content-Type':'application/json'}};
  if(body) opts.body=JSON.stringify(body);
  const r=await fetch(url,opts);
  document.getElementById('out').textContent=JSON.stringify(await r.json(),null,2);
}
callApi('/study/latest','GET');
</script></body></html>"""
    return HTMLResponse(content=html)
