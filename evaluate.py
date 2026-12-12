import difflib, json
from sklearn.metrics import precision_recall_fscore_support

def text_score(a, b):
    return difflib.SequenceMatcher(None, a, b).ratio()

def jaccard(a, b):
    A, B = set(a.lower().split()), set(b.lower().split())
    return len(A & B) / max(len(A | B), 1)

def semantic_score(a, b):
    raise NotImplementedError("call your semantic-diff model here")

pairs = json.load(open("pairs.json"))  # [{"a": ..., "b": ..., "label": "same"|"changed"}]
y_true = [p["label"] == "changed" for p in pairs]

def evaluate(scorer, name):
    scores = [scorer(p["a"], p["b"]) for p in pairs]
    # Lower similarity = more likely changed. Predict changed when score < threshold.
    # Pick the threshold on the first half, evaluate on the second.
    half = len(pairs) // 2
    best_t = max(
        (t / 100 for t in range(101)),
        key=lambda t: precision_recall_fscore_support(
            [y for y in y_true[:half]],
            [s < t for s in scores[:half]], average="binary", zero_division=0)[2],
    )
    p, r, f, _ = precision_recall_fscore_support(
        y_true[half:], [s < best_t for s in scores[half:]],
        average="binary", zero_division=0)
    print(f"{name:12s} thr={best_t:.2f}  P={p:.2f}  R={r:.2f}  F1={f:.2f}")

evaluate(text_score, "difflib")
evaluate(jaccard, "jaccard")
evaluate(semantic_score, "semantic")