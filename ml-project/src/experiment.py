"""Chronological model selection, threshold tuning, and held-out evaluation."""
import numpy as np
import pandas as pd
import torch
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score, confusion_matrix, f1_score, precision_recall_curve,
    recall_score, roc_auc_score,
)
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from torch import nn

from teaching_data import (
    CATEGORICAL, NUMERIC, SEED, TARGET, TRAIN_END, VALIDATION_END, WINDOWS,
    historical_aggregates,
)

MODELS = {
    "baseline": ("정형 기준 모형", [0.03, 0.3, 3.0]),
    "aggregates": ("과거 요약 통계 모형", [0.003, 0.03, 0.3]),
    "hybrid": ("정형·시계열 하이브리드", [8, 16]),
}


def table_preprocessor(numeric):
    return ColumnTransformer([
        ("numeric", make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                                  StandardScaler()), numeric),
        ("categorical", make_pipeline(
            SimpleImputer(strategy="constant", fill_value="__missing__"),
            OneHotEncoder(handle_unknown="ignore", sparse_output=False)), CATEGORICAL),
    ])


class HybridNetwork(nn.Module):
    def __init__(self, tabular_width, hidden_width, sequence_width):
        super().__init__()
        self.table = nn.Sequential(nn.Linear(tabular_width, 12), nn.ReLU())
        self.sequence = nn.GRU(sequence_width, hidden_width, batch_first=True)
        self.output = nn.Sequential(
            nn.Linear(12 + hidden_width * (1 + len(WINDOWS)), 16),
            nn.ReLU(),
            nn.Linear(16, 1),
        )

    def forward(self, table, sequence):
        states, _ = self.sequence(sequence)
        history = [states[:, -1]] + [states[:, -length:].mean(dim=1) for length in WINDOWS]
        return self.output(torch.cat([self.table(table), *history], dim=1)).squeeze(1)


def fit_hybrid(table, sequence, y, fit, width):
    torch.manual_seed(SEED)
    preprocessor = table_preprocessor(NUMERIC)
    preprocessor.fit(table.iloc[fit])
    seq_processor = make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                                  StandardScaler())
    seq_processor.fit(sequence[fit].reshape(-1, sequence.shape[2]))

    def inputs(index):
        raw = sequence[index]
        transformed = seq_processor.transform(raw.reshape(-1, raw.shape[2]))
        return (
            torch.as_tensor(preprocessor.transform(table.iloc[index]), dtype=torch.float32),
            torch.as_tensor(transformed.reshape(len(index), raw.shape[1], -1), dtype=torch.float32),
        )

    train_table, train_seq = inputs(fit)
    target = torch.as_tensor(y[fit], dtype=torch.float32)
    model = HybridNetwork(train_table.shape[1], width, train_seq.shape[2])
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=(len(target) - target.sum()) / target.sum())
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.02)
    model.train()
    for _ in range(18):
        for indices in torch.randperm(len(target)).split(64):
            optimizer.zero_grad()
            logits = model(train_table[indices], train_seq[indices])
            loss_fn(logits, target[indices]).backward()
            optimizer.step()
    model.eval()

    def predict(indices):
        with torch.inference_mode():
            return model(*inputs(indices)).sigmoid().numpy()

    return predict


def fit_model(kind, parameter, tables, sequence, y, fit):
    table = tables[kind]
    if kind == "hybrid":
        return fit_hybrid(table, sequence, y, fit, parameter)
    numeric = [column for column in table if column not in CATEGORICAL]
    model = make_pipeline(
        table_preprocessor(numeric),
        LogisticRegression(C=parameter, class_weight="balanced", max_iter=1500),
    )
    model.fit(table.iloc[fit], y[fit])

    def predict(indices):
        return model.predict_proba(table.iloc[indices])[:, 1]

    return predict


def period(records, y, indices):
    return {
        "first": records.date.iloc[indices[0]].date().isoformat(),
        "last": records.date.iloc[indices[-1]].date().isoformat(),
        "n": len(indices),
        "positives": int(y[indices].sum()),
        "classes": np.unique(y[indices]).tolist(),
    }


def choose_threshold(y, scores):
    if len(np.unique(y)) < 2:
        raise ValueError("Outer validation needs both classes for threshold selection")
    precision, recall, thresholds = precision_recall_curve(y, scores)
    denominator = precision[:-1] + recall[:-1]
    f1 = np.divide(2 * precision[:-1] * recall[:-1], denominator,
                   out=np.zeros_like(denominator), where=denominator > 0)
    return float(thresholds[np.flatnonzero(f1 == f1.max())[-1]])


def evaluate(y, scores, threshold):
    binary = scores >= threshold
    both_classes = len(np.unique(y)) == 2
    tn, fp, fn, tp = confusion_matrix(y, binary, labels=[0, 1]).ravel()
    return {
        "ap": float(average_precision_score(y, scores)) if both_classes else None,
        "roc_auc": float(roc_auc_score(y, scores)) if both_classes else None,
        "recall": float(recall_score(y, binary, zero_division=0)),
        "f1": float(f1_score(y, binary, zero_division=0)),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def run_experiment(records, windows):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    y = records[TARGET].to_numpy()
    train = np.arange(TRAIN_END)
    validation = np.arange(TRAIN_END, VALIDATION_END)
    test = np.arange(VALIDATION_END, len(records))
    assert records.date.is_monotonic_increasing and records.date.is_unique
    assert records.date.iloc[train[-1]] < records.date.iloc[validation[0]]
    assert records.date.iloc[validation[-1]] < records.date.iloc[test[0]]

    folds = list(TimeSeriesSplit(n_splits=5).split(train))
    result = {
        "periods": {name: period(records, y, ids) for name, ids in [
            ("train", train), ("validation", validation), ("test", test)]},
        "folds": [],
        "models": {},
    }
    for i, (fit, validate) in enumerate(folds, 1):
        assert records.date.iloc[fit[-1]] < records.date.iloc[validate[0]]
        fit_period = period(records, y, fit)
        val_period = period(records, y, validate)
        result["folds"].append({
            "fold": i, "train": fit_period, "validation": val_period,
            "status": "정상" if len(fit_period["classes"]) == len(val_period["classes"]) == 2
            else "단일 클래스: 평균 정밀도 산정 제외",
        })

    table = records[NUMERIC + CATEGORICAL]
    tables = {
        "baseline": table,
        "aggregates": pd.concat([table, historical_aggregates(windows)], axis=1),
        "hybrid": table,
    }
    sequence = windows[max(WINDOWS)]
    predictions = records.iloc[test].copy().reset_index(drop=True)
    for kind, (name, candidates) in MODELS.items():
        search = []
        for parameter in candidates:
            ap_by_fold = []
            for fold, (fit, validate) in zip(result["folds"], folds, strict=True):
                if fold["status"] != "정상":
                    ap_by_fold.append(None)
                    continue
                predict = fit_model(kind, parameter, tables, sequence, y, fit)
                scores = predict(validate)
                ap_by_fold.append(float(average_precision_score(y[validate], scores)))
            scored = [ap for ap in ap_by_fold if ap is not None]
            search.append({
                "parameter": parameter, "fold_ap": ap_by_fold,
                "mean_ap": float(np.mean(scored)) if scored else None,
            })
        selected = max(search, key=lambda row: (
            row["mean_ap"] if row["mean_ap"] is not None else -np.inf
        ))
        parameter = selected["parameter"]
        predict = fit_model(kind, parameter, tables, sequence, y, train)
        validation_scores = predict(validation)
        threshold = choose_threshold(y[validation], validation_scores)
        test_scores = predict(test)
        predictions[f"{kind}_score"] = test_scores
        predictions[f"{kind}_prediction"] = (test_scores >= threshold).astype(int)
        result["models"][kind] = {
            "name": name, "parameter": parameter, "search": search, "threshold": threshold,
            "validation": evaluate(y[validation], validation_scores, threshold),
            "test": evaluate(y[test], test_scores, threshold),
        }
    return result, predictions
