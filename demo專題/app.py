"""本機網頁：Flask 提供頁面與 API。執行：python app.py，開 http://127.0.0.1:5050"""
import os
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_HOME", "/private/tmp/claude-501/hf")
import json
from pathlib import Path
import pandas as pd
from flask import Flask, Response, jsonify, request

here = Path(__file__).parent
app = Flask(__name__)
_model = {}  # lazy：第一次 predict 才載入

def load_model():
    if not _model:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        d = here / "model"
        labels = json.loads((d / "labels.json").read_text(encoding="utf-8"))
        if isinstance(labels, dict):  # {"0":"urgent",...} 或 {"urgent":0,...}
            k0 = next(iter(labels))
            labels = [labels[k] for k in sorted(labels, key=int)] if k0.isdigit() else sorted(labels, key=labels.get)
        tok = AutoTokenizer.from_pretrained(d)
        mdl = AutoModelForSequenceClassification.from_pretrained(d).eval()
        _model.update(tok=tok, mdl=mdl, labels=labels, torch=torch)
    return _model

@app.get("/")
def index():
    df = pd.concat([pd.read_csv(here / f) for f in ("data_a.csv", "data_b.csv")]).drop_duplicates("message")
    data = json.dumps(df.fillna("").to_dict("records"), ensure_ascii=False).replace("</", "<\\/")
    html = (here / "page.html").read_text(encoding="utf-8").replace("__DATA__", data)
    return Response(html, mimetype="text/html")

@app.get("/api/results")
def results():
    try:
        out = {"results": json.loads((here / "results.json").read_text(encoding="utf-8")),
               "preds": json.loads((here / "preds.json").read_text(encoding="utf-8"))}
    except FileNotFoundError as e:
        return jsonify(error=f"找不到 {Path(e.filename).name}"), 503
    out["sources"] = {f: len(pd.read_csv(here / f)) for f in ("data_a.csv", "data_b.csv")}
    return jsonify(out)

@app.post("/api/predict")
def predict():
    j = request.get_json(silent=True) or {}
    text = (j.get("text") or "").strip()
    if not text:
        return jsonify(error="請輸入訊息"), 400
    sender = (j.get("sender") or "").strip() or "未知"
    try:
        m = load_model()
    except Exception as e:
        return jsonify(error="模型尚未準備好：" + str(e)[:200]), 503
    t = m["torch"]
    enc = m["tok"](f"{sender}：{text}", return_tensors="pt", truncation=True, max_length=64)
    with t.no_grad():
        p = t.softmax(m["mdl"](**enc).logits[0], -1).tolist()
    probs = dict(zip(m["labels"], p))
    return jsonify(probs=probs, pred=max(probs, key=probs.get))

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5050)
