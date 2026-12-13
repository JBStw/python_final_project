# usage: HF_HOME=... python train.py  (run in the work folder)
import time, json, random, numpy as np, pandas as pd, torch
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from transformers import AutoTokenizer, AutoModelForSequenceClassification

SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
L = ["urgent", "normal", "low"]; l2i = {l: i for i, l in enumerate(L)}

tr, te = pd.read_csv("train.csv"), pd.read_csv("test.csv")  # reuse the existing split, no re-split
n_all = len(tr) + len(te)
print("train", len(tr), "test", len(te))

txt = lambda d: (d.sender.astype(str) + "：" + d.message.astype(str)).tolist()
ytr, yte = tr.label.map(l2i).values, te.label.map(l2i).values
res = {"n_all": 200, "n_dedup": n_all, "n_train": len(tr), "n_test": len(te)}

def metrics(pred):
    return {"acc": accuracy_score(yte, pred), "macro_f1": f1_score(yte, pred, average="macro"),
            "report": classification_report(yte, pred, labels=[0,1,2], target_names=L, output_dict=True, zero_division=0),
            "cm": confusion_matrix(yte, pred, labels=[0,1,2]).tolist()}

# baselines
maj = np.bincount(ytr).argmax()
res["majority"] = metrics(np.full(len(yte), maj)); res["majority"]["class"] = L[maj]
vec = TfidfVectorizer(analyzer="char", ngram_range=(1, 2))
lr = LogisticRegression(max_iter=1000, random_state=SEED).fit(vec.fit_transform(txt(tr)), ytr)
res["tfidf"] = metrics(lr.predict(vec.transform(txt(te))))

# BERT
M = "google-bert/bert-base-chinese"
tok = AutoTokenizer.from_pretrained(M)
model = AutoModelForSequenceClassification.from_pretrained(M, num_labels=3)
enc = lambda t: tok(t, truncation=True, max_length=64, padding="max_length", return_tensors="pt")
Xtr, Xte = enc(txt(tr)), enc(txt(te))
ytr_t = torch.tensor(ytr)

def run(dev):
    m = model.to(dev); m.train()
    opt = torch.optim.AdamW(m.parameters(), lr=2e-5)
    g = torch.Generator().manual_seed(SEED)
    losses = []
    for ep in range(5):
        perm = torch.randperm(len(ytr), generator=g); tot = 0
        for i in range(0, len(perm), 16):
            ix = perm[i:i+16]
            out = m(input_ids=Xtr["input_ids"][ix].to(dev), attention_mask=Xtr["attention_mask"][ix].to(dev),
                    token_type_ids=Xtr["token_type_ids"][ix].to(dev), labels=ytr_t[ix].to(dev))
            out.loss.backward(); opt.step(); opt.zero_grad(); tot += out.loss.item() * len(ix)
        losses.append(round(tot/len(ytr), 4))
        print(f"epoch {ep+1} train_loss {tot/len(ytr):.4f}", flush=True)
    m.eval()
    with torch.no_grad():
        return m(**{k: v.to(dev) for k, v in Xte.items()}).logits.argmax(-1).cpu().numpy(), losses

t0 = time.time()
try:
    dev = "mps"; pred, losses = run(dev)
except Exception as e:
    print("MPS failed, fallback CPU:", repr(e)[:200])
    model = AutoModelForSequenceClassification.from_pretrained(M, num_labels=3)
    torch.manual_seed(SEED); dev = "cpu"; pred, losses = run(dev)
res["bert"] = metrics(pred); res["bert"]["seconds"] = time.time() - t0; res["bert"]["device"] = dev
res["epoch_loss"] = losses

# save model + per-row predictions (train and test)
model.save_pretrained("model"); tok.save_pretrained("model")
json.dump(L, open("model/labels.json", "w"), ensure_ascii=False)  # index order = model output order
model.eval(); out = []
with torch.no_grad():
    for split, d in (("train", tr), ("test", te)):
        X = enc(txt(d))
        pr = torch.softmax(model(**{k: v.to(dev) for k, v in X.items()}).logits, -1).cpu().numpy()
        for r, p in zip(d.itertuples(), pr):
            out.append(dict(sender=r.sender, message=r.message, label=r.label, split=split,
                            probs={l: round(float(x), 4) for l, x in zip(L, p)}, pred=L[int(p.argmax())]))
json.dump(out, open("preds.json", "w"), ensure_ascii=False, indent=1)
res["bert_errors"] = [dict(sender=r.sender, message=r.message, true=r.label, pred=L[p])
                      for r, p in zip(te.itertuples(), pred) if L[p] != r.label]
json.dump(res, open("results.json", "w"), ensure_ascii=False, indent=1)
for k in ("majority", "tfidf", "bert"):
    print(k, round(res[k]["acc"], 4), round(res[k]["macro_f1"], 4))
print("bert secs", res["bert"]["seconds"], dev)
