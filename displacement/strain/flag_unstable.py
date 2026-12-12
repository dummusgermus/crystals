"""Can unstable strain cells be flagged cheaply? (.venv)  python displacement/strain/flag_unstable.py -> strain/flag.json
Target: rearranging (max|d|>1 A) or collective cell. Signals: pristine host stability test (host_unstable.json) and the
predicted max |d| of the models (m7 saw unstable cells in training, m7c only clean ones)."""
import json, os
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__))
def auc(y, x):
    o = np.argsort(x); r = np.empty(len(x)); r[o] = np.arange(1, len(x) + 1); n1 = y.sum(); n0 = len(y) - n1
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
def main():
    out = {}
    for name, croot in (("zeroshot", "zs"), ("m7", "m7"), ("m7c", "m7c")):
        for k in range(3):
            rows = json.load(open(os.path.join(HERE, "eval", f"{name}_sp{k}.json")))["rows"]
            P = torch.load(os.path.join(HERE, croot, "preds", f"{name}_sp{k}.pt"), weights_only=False)
            pm = {p["folder"]: float(np.linalg.norm(np.asarray(p["disp"]), axis=1).max()) for p in P}
            for r in rows:
                o = out.setdefault(r["folder"], dict(r=r)); o[name] = pm.get(r["folder"], np.nan)
    R = list(out.values())
    yu = np.array([o["r"]["rearr"] or o["r"]["collective"] for o in R]); ya = np.array([o["r"]["unstable"] for o in R])
    h = np.array([o["r"]["host_unstable"] for o in R])
    res = dict(n=len(R), rate_rearr_coll=float(yu.mean()), rate_unstable=float(ya.mean()),
               host_flag=dict(recall=float(h[yu].mean()), precision=float(yu[h].mean()), rearr_rate_on_stable_host=float(yu[~h].mean())))
    for n in ("zeroshot", "m7", "m7c"):
        x = np.array([o[n] for o in R])
        res[n] = dict(auc=auc(yu, x), auc_on_stable_host=auc(yu[~h], x[~h]),
                      th={str(t): dict(flag=float((x > t).mean()), recall=float((x > t)[yu].mean()), precision=float(yu[x > t].mean()))
                          for t in (0.3, 0.5, 0.7, 1.0)})
        for t in (0.5, 0.7, 1.0):
            f = h | (x > t)
            res[n][f"host_or_{t}"] = dict(recall=float(f[yu].mean()), stable_lost=float(f[~ya].mean()), precision_any=float(ya[f].mean()))
    json.dump(res, open(os.path.join(HERE, "flag.json"), "w"), indent=1); print(json.dumps(res, indent=1))
if __name__ == "__main__":
    main()
