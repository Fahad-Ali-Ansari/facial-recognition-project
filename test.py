# CELL 9: testing only. Settings are picked on val, results reported on test.
import json, random, sys
from pathlib import Path
import numpy as np, torch, cv2
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, roc_auc_score
from sklearn.manifold import TSNE
from model import load_model, crop_lfw, to_tensor

random.seed(42)
model = load_model()
split = json.load(open("split.json"))
people = {}
for p in sorted(Path(sys.argv[1]).rglob("*.jpg")):
    people.setdefault(p.parent.name, []).append(p)

def embed(paths):
    with torch.no_grad():
        return model(torch.stack([to_tensor(crop_lfw(p)) for p in paths])).numpy()

def load(group):
    return {n: embed(people[n]) for n in split[group]}

def pairs(E):   # equal numbers of same and different pairs
    multi = [n for n in E if len(E[n]) > 1]
    out = []
    for n in multi:
        for _ in range(min(len(E[n]), 10)):
            i, j = random.sample(range(len(E[n])), 2)
            out.append((n, i, n, j, 1))
    for _ in range(len(out)):
        a, b = random.sample(list(E), 2)
        out.append((a, random.randrange(len(E[a])), b, random.randrange(len(E[b])), 0))
    d = np.array([np.linalg.norm(E[a][i] - E[b][j]) for a, i, b, j, _ in out])
    return out, d, np.array([o[4] for o in out])

val, test = load("val"), load("test")

# Verification: threshold chosen on val
_, d, y = pairs(val)
thr = max(np.linspace(0, 2, 201), key=lambda t: ((d[y == 1] < t).mean() + (d[y == 0] >= t).mean()) / 2)
info, d, y = pairs(test)
pred = (d < thr).astype(int)
print(f"Threshold {thr:.2f} | accuracy {(pred == y).mean():.3f} | AUC {roc_auc_score(y, -d):.3f}")

fpr, tpr, _ = roc_curve(y, -d)
plt.figure(); plt.plot(fpr, tpr); plt.plot([0, 1], [0, 1], "--")
plt.xlabel("False positive rate"); plt.ylabel("True positive rate"); plt.savefig("roc.png")

plt.figure()
plt.hist(d[y == 1], 50, alpha=0.6, label="same"); plt.hist(d[y == 0], 50, alpha=0.6, label="different")
plt.axvline(thr, color="k"); plt.legend(); plt.xlabel("distance"); plt.savefig("histogram.png")

# Identification: 4+ photos = known (half enrolled, half tested); others = unknown
def identify(E, method, t):
    known = [n for n in E if len(E[n]) >= 4]
    gallery, queries = [], []
    for n in known:
        half = len(E[n]) // 2
        g = E[n][:half]
        if method == "centroid":
            c = g.mean(0); g = [c / np.linalg.norm(c)]
        gallery += [(n, v) for v in g]
        queries += [(n, v) for v in E[n][half:]]
    strangers = [("Unknown", E[n][0]) for n in E if len(E[n]) < 4][:len(queries)]
    G = np.array([v for _, v in gallery])
    def acc(items):
        right = 0
        for true, v in items:
            dist = np.linalg.norm(G - v, axis=1)
            i = dist.argmin()
            right += (gallery[i][0] if dist[i] < t else "Unknown") == true
        return right / len(items)
    return acc(queries), acc(strangers)

best = max(((m, t) for m in ("nearest", "centroid") for t in np.linspace(0.2, 1.4, 61)),
           key=lambda mt: sum(identify(val, *mt)))
for m in ("nearest", "centroid"):
    t = max(np.linspace(0.2, 1.4, 61), key=lambda t: sum(identify(val, m, t)))
    print("val", m, identify(val, m, t))
known, unknown = identify(test, *best)
print(f"Method {best[0]}, threshold {best[1]:.2f} | known correct {known:.3f} | unknown rejected {unknown:.3f}")
json.dump({"method": best[0], "threshold": float(best[1])}, open("config.json", "w"))

# t-SNE of the 8 test people with most photos
top = sorted(test, key=lambda n: -len(test[n]))[:8]
X = np.vstack([test[n][:30] for n in top])
labels = np.repeat(range(8), [len(test[n][:30]) for n in top])
Z = TSNE(perplexity=15, random_state=42).fit_transform(X)
plt.figure(); plt.scatter(Z[:, 0], Z[:, 1], c=labels, cmap="tab10"); plt.savefig("tsne.png")

# Correct and wrong verification examples
rows = list(np.where(pred == y)[0][[0, 1, -1, -2]]) + list(np.where(pred != y)[0][[0, 1, -1, -2]])
fig, ax = plt.subplots(8, 2, figsize=(5, 18))
for r, k in enumerate(rows):
    a, i, b, j, same = info[k]
    for c, (n, idx) in enumerate(((a, i), (b, j))):
        ax[r, c].imshow(cv2.cvtColor(crop_lfw(people[n][idx]), cv2.COLOR_BGR2RGB)); ax[r, c].axis("off")
    ax[r, 0].set_title(f"{'correct' if pred[k] == same else 'WRONG'}: d={d[k]:.2f}, same={same}", fontsize=9)
plt.tight_layout(); plt.savefig("examples.png")
