import numpy as np
import json
from typing import List, Tuple, Any
import math

# Simple train_test_split implementation
def train_test_split(X, y, test_size=0.2, random_state=None, stratify=None):
    """Return X_train, X_test, y_train, y_test.
    Supports list or numpy array inputs. If ``stratify`` is provided, performs stratified split.
    """
    if random_state is not None:
        np.random.seed(random_state)
    X = np.asarray(X)
    y = np.asarray(y)
    if stratify is not None:
        # stratified split based on class labels in ``stratify``
        classes, class_counts = np.unique(stratify, return_counts=True)
        train_idx = []
        test_idx = []
        for cls in classes:
            cls_idx = np.where(stratify == cls)[0]
            np.random.shuffle(cls_idx)
            split = int(len(cls_idx) * (1 - test_size))
            train_idx.extend(cls_idx[:split].tolist())
            test_idx.extend(cls_idx[split:].tolist())
        train_idx = np.array(train_idx)
        test_idx = np.array(test_idx)
    else:
        indices = np.arange(len(X))
        np.random.shuffle(indices)
        split = int(len(X) * (1 - test_size))
        train_idx = indices[:split]
        test_idx = indices[split:]
    return X[train_idx], X[test_idx], y[train_idx], y[test_idx]

# Simple TF‑IDF vectorizer (very naive)
class SimpleTfidfVectorizer:
    def __init__(self, max_features: int = None, ngram_range: Tuple[int, int] = (1, 1), stop_words: str = None):
        self.max_features = max_features
        self.ngram_range = ngram_range
        self.stop_words = set()
        if stop_words == "english":
            self.stop_words = {"the", "and", "is", "in", "it", "of", "to", "a", "for", "on", "with", "as", "by", "that", "this", "was", "were", "be", "or", "at", "from"}
        self.vocabulary_: dict = {}
        self.idf_: np.ndarray = np.array([])

    def _tokenize(self, text: str) -> List[str]:
        tokens = [t for t in text.lower().split() if t and t not in self.stop_words]
        min_n, max_n = self.ngram_range
        ngrams = []
        for n in range(min_n, max_n + 1):
            for i in range(len(tokens) - n + 1):
                ngrams.append("_".join(tokens[i:i+n]))
        return ngrams

    def fit(self, raw_documents: List[str]):
        doc_freq = {}
        total_docs = len(raw_documents)
        for doc in raw_documents:
            seen = set()
            for token in self._tokenize(doc):
                if token not in seen:
                    doc_freq[token] = doc_freq.get(token, 0) + 1
                    seen.add(token)
        sorted_terms = sorted(doc_freq.items(), key=lambda kv: kv[1], reverse=True)
        if self.max_features is not None:
            sorted_terms = sorted_terms[:self.max_features]
        self.vocabulary_ = {term: idx for idx, (term, _) in enumerate(sorted_terms)}
        self.idf_ = np.log((1 + total_docs) / (1 + np.array([doc_freq[t] for t in self.vocabulary_]))) + 1.0
        return self

    def transform(self, raw_documents: List[str]):
        rows, cols, data = [], [], []
        for row_idx, doc in enumerate(raw_documents):
            term_counts = {}
            for token in self._tokenize(doc):
                if token in self.vocabulary_:
                    term_counts[token] = term_counts.get(token, 0) + 1
            if not term_counts:
                continue
            max_tf = max(term_counts.values())
            for term, cnt in term_counts.items():
                col_idx = self.vocabulary_[term]
                tf = 0.5 + 0.5 * cnt / max_tf
                tfidf = tf * self.idf_[col_idx]
                rows.append(row_idx)
                cols.append(col_idx)
                data.append(tfidf)
        try:
            from scipy.sparse import csr_matrix
            return csr_matrix((data, (rows, cols)), shape=(len(raw_documents), len(self.vocabulary_)))
        except Exception:
            mat = np.zeros((len(raw_documents), len(self.vocabulary_)), dtype=float)
            for r, c, d in zip(rows, cols, data):
                mat[r, c] = d
            return mat

    def fit_transform(self, raw_documents: List[str]):
        return self.fit(raw_documents).transform(raw_documents)

# Simple MLP classifier – binary classification only
class SimpleMLPClassifier:
    def __init__(self, hidden_layer_sizes: Tuple[int, ...] = (100,), activation: str = "relu", solver: str = "adam", alpha: float = 0.0001, learning_rate_init: float = 0.001, max_iter: int = 200, batch_size: str = "auto", random_state: int = None, verbose: bool = False):
        self.hidden_layer_sizes = hidden_layer_sizes
        self.activation = activation
        self.solver = solver
        self.alpha = alpha
        self.lr = learning_rate_init
        self.max_iter = max_iter
        self.batch_size = batch_size
        self.random_state = random_state
        self.verbose = verbose
        self._is_fitted = False

    def _activate(self, Z):
        if self.activation == "relu":
            return np.maximum(0, Z)
        elif self.activation == "tanh":
            return np.tanh(Z)
        elif self.activation == "logistic":
            return 1 / (1 + np.exp(-Z))
        else:
            raise ValueError(f"Unsupported activation: {self.activation}")

    def _activate_grad(self, A):
        if self.activation == "relu":
            return (A > 0).astype(float)
        elif self.activation == "tanh":
            return 1 - A ** 2
        elif self.activation == "logistic":
            return A * (1 - A)
        else:
            raise ValueError(f"Unsupported activation: {self.activation}")

    def _softmax(self, Z):
        exp_z = np.exp(Z - np.max(Z, axis=1, keepdims=True))
        return exp_z / np.sum(exp_z, axis=1, keepdims=True)

    def fit(self, X, y):
        if hasattr(X, "toarray"):
            X = X.toarray()
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        n_samples, n_features = X.shape
        n_outputs = len(np.unique(y))
        if n_outputs == 2:
            n_outputs = 2
        layer_sizes = [n_features] + list(self.hidden_layer_sizes) + [n_outputs]
        rng = np.random.default_rng(self.random_state)
        self.coefs_ = []
        self.intercepts_ = []
        for i in range(len(layer_sizes) - 1):
            self.coefs_.append(rng.normal(0.0, 0.1, size=(layer_sizes[i], layer_sizes[i+1])))
            self.intercepts_.append(np.zeros(layer_sizes[i+1]))
        for it in range(self.max_iter):
            activations = [X]
            for idx in range(len(self.coefs_) - 1):
                Z = activations[-1] @ self.coefs_[idx] + self.intercepts_[idx]
                activations.append(self._activate(Z))
            Z_last = activations[-1] @ self.coefs_[-1] + self.intercepts_[-1]
            if n_outputs == 2:
                prob = 1 / (1 + np.exp(-Z_last))
                prob = np.hstack([1 - prob, prob])
            else:
                prob = self._softmax(Z_last)
            activations.append(prob)
            if self.verbose and (it % 20 == 0 or it == self.max_iter - 1):
                eps = 1e-12
                loss = -np.mean(np.log(prob[np.arange(n_samples), y] + eps))
                print(f"Iter {it}, loss={loss:.4f}")
            delta = prob.copy()
            delta[np.arange(n_samples), y] -= 1
            for i in reversed(range(len(self.coefs_))):
                A_prev = activations[i]
                grad_w = A_prev.T @ delta / n_samples + self.alpha * self.coefs_[i]
                grad_b = delta.mean(axis=0)
                self.coefs_[i] -= self.lr * grad_w
                self.intercepts_[i] -= self.lr * grad_b
                if i > 0:
                    delta = (delta @ self.coefs_[i].T) * self._activate_grad(A_prev)
        self._is_fitted = True
        return self

    def predict_proba(self, X):
        if not self._is_fitted:
            raise RuntimeError("Model not fitted yet.")
        if hasattr(X, "toarray"):
            X = X.toarray()
        X = np.asarray(X, dtype=float)
        A = X
        for i in range(len(self.coefs_) - 1):
            Z = A @ self.coefs_[i] + self.intercepts_[i]
            A = self._activate(Z)
        Z_last = A @ self.coefs_[-1] + self.intercepts_[-1]
        n_outputs = self.coefs_[-1].shape[1]
        if n_outputs == 2:
            prob = 1 / (1 + np.exp(-Z_last))
            prob = np.hstack([1 - prob, prob])
        else:
            prob = self._softmax(Z_last)
        return prob

    def predict(self, X):
        return np.argmax(self.predict_proba(X), axis=1)

# Light classification_report mimic
def classification_report(y_true, y_pred, output_dict=False):
    classes = sorted(set(y_true) | set(y_pred))
    report = {}
    for cls in classes:
        tp = sum((yt == cls and yp == cls) for yt, yp in zip(y_true, y_pred))
        fp = sum((yt != cls and yp == cls) for yt, yp in zip(y_true, y_pred))
        fn = sum((yt == cls and yp != cls) for yt, yp in zip(y_true, y_pred))
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        support = sum(yt == cls for yt in y_true)
        report[cls] = {"precision": precision, "recall": recall, "f1-score": f1, "support": support}
    macro_prec = sum(r["precision"] for r in report.values()) / len(report)
    macro_rec = sum(r["recall"] for r in report.values()) / len(report)
    macro_f1 = sum(r["f1-score"] for r in report.values()) / len(report)
    macro_support = sum(r["support"] for r in report.values())
    report["macro avg"] = {"precision": macro_prec, "recall": macro_rec, "f1-score": macro_f1, "support": macro_support}
    if output_dict:
        return report
    else:
        lines = ["             precision    recall  f1-score   support"]
        for cls in classes:
            r = report[cls]
            lines.append(f"{cls:<12} {r['precision']:.2f}      {r['recall']:.2f}   {r['f1-score']:.2f}      {r['support']}")
        lines.append(f"{'macro avg':<12} {macro_prec:.2f}      {macro_rec:.2f}   {macro_f1:.2f}      {macro_support}")
        return "\n".join(lines)
