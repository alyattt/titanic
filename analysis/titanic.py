"""Учебный проект: выживание пассажиров «Титаника». Точка входа: main()."""
from pathlib import Path
import argparse
import hashlib
import json

import matplotlib
matplotlib.use("Agg")  # Сохраняем рисунки, не открывая окна.
import matplotlib.pyplot as plt
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             f1_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent
SEED = 42
NUM = ["Age", "SibSp", "Parch", "Fare"]
CAT = ["Sex", "Pclass", "Embarked"]
METRICS = {"accuracy": "accuracy", "f1": "f1", "roc_auc": "roc_auc"}
plt.rcParams.update({"figure.dpi": 120, "savefig.dpi": 175, "axes.spines.top": False,
                     "axes.spines.right": False, "font.family": "DejaVu Sans"})


def prepare_features(data):
    """Построчные признаки: расчёт не использует ответы или соседние строки."""
    x = data[NUM + CAT].copy()
    x["FamilySize"] = x["SibSp"] + x["Parch"] + 1
    x["IsAlone"] = x["FamilySize"].eq(1).where(x["FamilySize"].notna()).astype(float)
    title = data["Name"].str.extract(r",\s*([^\.]+)\.", expand=False).str.strip()
    title = title.replace({"Mlle": "Miss", "Ms": "Miss", "Mme": "Mrs"})
    x["Title"] = title.where(title.isin(["Mr", "Mrs", "Miss", "Master"]), "Other")
    return x


def make_pipeline(model, model_name, extended):
    nums = NUM + (["FamilySize", "IsAlone"] if extended else [])
    cats = CAT + (["Title"] if extended else [])
    num_steps = [("fill", SimpleImputer(strategy="median"))]
    if model_name == "Логистическая регрессия":
        num_steps.append(("scale", StandardScaler()))
    cat = Pipeline([("fill", SimpleImputer(strategy="most_frequent")),
                    ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])
    preprocess = ColumnTransformer([("num", Pipeline(num_steps), nums), ("cat", cat, cats)])
    # При каждом обучении, в том числе внутри CV, заполнение и кодирование
    # настраиваются только на текущей обучающей части.
    return Pipeline([("preprocess", preprocess), ("model", model)]), nums + cats


def save_table(data, out, file, index=False):
    data.to_csv(out / file, index=index, encoding="utf-8-sig", float_format="%.6f")


def save_plot(fig, out, file):
    fig.savefig(out / file, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def exploratory(data, out):
    missing = pd.DataFrame({"Признак": data.columns, "Пропуски": data.isna().sum().values})
    missing["Доля, %"] = 100 * missing["Пропуски"] / len(data)
    save_table(missing, out, "01_missing.csv")
    group = (data.groupby(["Pclass", "Sex"], as_index=False)["Survived"]
             .agg(Пассажиров="size", Выжило="sum", Доля="mean"))
    save_table(group, out, "02_survival_groups.csv")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].hist(data["Age"].dropna(), bins=16, color="#286c80", edgecolor="white")
    axes[0].set(title="Возраст пассажиров с известным возрастом",
                xlabel="Возраст, лет", ylabel="Количество")
    share = group.pivot(index="Pclass", columns="Sex", values="Доля")
    share = share.rename(columns={"female": "Женщины", "male": "Мужчины"})
    share.mul(100).plot.bar(ax=axes[1], color=["#286c80", "#c67745"], rot=0)
    axes[1].set(title="Выживаемость по полу и классу",
                xlabel="Класс билета", ylabel="Выжило, %", ylim=(0, 100))
    axes[1].legend(title=None)
    fig.tight_layout()
    save_plot(fig, out, "02_eda.png")


def scores(y, pred, prob):
    return {"accuracy": accuracy_score(y, pred), "f1": f1_score(y, pred, zero_division=0),
            "roc_auc": roc_auc_score(y, prob)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "train.csv")
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    if not args.data.is_file():
        parser.error(f"Рядом со скриптом нужен размеченный train.csv. Файл не найден: {args.data}")
    data = pd.read_csv(args.data)
    missing = set(NUM + CAT + ["Name", "Survived"]) - set(data.columns)
    if missing:
        parser.error("Нужен train.csv (не test.csv). Нет полей: " + ", ".join(sorted(missing)))
    if data["Survived"].isna().any() or set(data["Survived"]) != {0, 1}:
        parser.error("Survived должен содержать обе метки: 0 и 1, без пропусков.")
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    exploratory(data, out)

    x, y = prepare_features(data), data["Survived"].astype(int)
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.20, stratify=y, random_state=SEED
    )
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    cv = list(splitter.split(x_train, y_train))
    models = {
        "Логистическая регрессия": LogisticRegression(max_iter=1000, random_state=SEED),
        "Случайный лес": RandomForestClassifier(n_estimators=150, max_depth=6,
                                                min_samples_leaf=3, random_state=SEED),
        "Градиентный бустинг": GradientBoostingClassifier(random_state=SEED),
    }
    cv_rows, candidates = [], {}
    for model_name, model in models.items():
        for extended in [False, True]:
            variant = "Расширенные" if extended else "Базовые"
            pipe, columns = make_pipeline(model, model_name, extended)
            values = cross_validate(pipe, x_train, y_train, cv=cv, scoring=METRICS,
                                    error_score="raise")
            row = {"Модель": model_name, "Признаки": variant}
            for metric in METRICS:
                row[metric] = values["test_" + metric].mean()
                row[metric + "_std"] = values["test_" + metric].std()
            cv_rows.append(row)
            candidates[(model_name, variant)] = (row["roc_auc"], pipe, columns)
    cv_table = pd.DataFrame(cv_rows).sort_values("roc_auc", ascending=False, kind="stable")
    save_table(cv_table, out, "03_cv.csv")
    winner = max(candidates, key=lambda key: candidates[key][0])
    # Из двух наборов каждого алгоритма берём лучший по CV.
    # Отложенная выборка до этого момента не участвует в выборе.
    chosen = [max((k for k in candidates if k[0] == name), key=lambda k: candidates[k][0])
              for name in models]
    base = x_test["Sex"].eq("female").astype(int)
    holdout = [{"Модель": "Правило по полу", "Признаки": "Sex", **scores(y_test, base, base)}]
    fitted = {}
    for key in chosen:
        _, pipe, columns = candidates[key]
        pipe.fit(x_train, y_train)
        pred = pipe.predict(x_test)
        prob = pipe.predict_proba(x_test)[:, 1]
        holdout.append({"Модель": key[0], "Признаки": key[1], **scores(y_test, pred, prob)})
        fitted[key] = (pipe, columns, pred)
    holdout_table = pd.DataFrame(holdout)
    save_table(holdout_table, out, "04_holdout.csv")
    fig, ax = plt.subplots(figsize=(9, 4))
    aliases = ["Правило по полу", "Лог. регрессия", "Случайный лес", "Град. бустинг"]
    holdout_table.set_axis(aliases)[list(METRICS)].rename(
        columns={"accuracy": "Accuracy", "f1": "F1", "roc_auc": "ROC-AUC"}
    ).plot.bar(ax=ax, rot=0, color=["#286c80", "#c67745", "#773b61"])
    ax.set(title="Сравнение на одной отложенной выборке", ylabel="Значение метрики", ylim=(0, 1))
    ax.legend(loc="upper center", ncol=3, frameon=False)
    save_plot(fig, out, "04_holdout.png")

    pipe, columns, pred = fitted[winner]
    fig, ax = plt.subplots(figsize=(5.4, 4.2))
    disp = ConfusionMatrixDisplay.from_predictions(
        y_test, pred, labels=[0, 1], display_labels=["Погиб", "Выжил"],
        colorbar=False, cmap="Blues", ax=ax
    )
    ax.set(title=winner[0], xlabel="Прогноз", ylabel="Фактический исход")
    save_plot(fig, out, "05_confusion.png")
    save_table(pd.DataFrame(disp.confusion_matrix,
                            index=["Факт: погиб", "Факт: выжил"],
                            columns=["Прогноз: погиб", "Прогноз: выжил"]), out,
               "05_confusion.csv", index=True)

    perm = permutation_importance(pipe, x_test[columns], y_test, n_repeats=25,
                                  scoring="roc_auc", random_state=SEED)
    importance = pd.DataFrame({"Признак": columns, "Падение ROC-AUC": perm.importances_mean,
                               "Разброс": perm.importances_std}).sort_values(
        "Падение ROC-AUC", ascending=False
    )
    save_table(importance, out, "06_importance.csv")
    fig, ax = plt.subplots(figsize=(7, 4.5))
    importance.iloc[::-1].plot.barh(x="Признак", y="Падение ROC-AUC", ax=ax,
                                    color="#286c80", legend=False)
    ax.axvline(0, color="#333333", lw=1)
    ax.set(title="Важность признаков для выбранной модели",
           xlabel="Среднее снижение ROC-AUC после перемешивания", ylabel="")
    save_plot(fig, out, "06_importance.png")

    summary = {"rows": len(data), "survived": int(y.sum()), "train_rows": len(y_train),
               "holdout_rows": len(y_test), "seed": SEED, "folds": len(cv),
               "winner": winner[0], "features": winner[1],
               "cv_roc_auc": candidates[winner][0],
               "csv_sha256": hashlib.sha256(args.data.read_bytes()).hexdigest(),
               "versions": {"pandas": pd.__version__, "sklearn": sklearn.__version__,
                            "matplotlib": matplotlib.__version__}}
    (out / "00_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                                         encoding="utf-8")
    print(f"Данные: {len(data)} строк, обучение: {len(y_train)}, проверка: {len(y_test)}.")
    print(f"Выбор по ROC-AUC на кросс-валидации: {winner[0]} ({winner[1].lower()}).")
    print(holdout_table.round(4).to_string(index=False))
    print(f"Результаты сохранены: {out.resolve()}")


if __name__ == "__main__":
    main()

