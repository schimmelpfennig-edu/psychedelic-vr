import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNetCV
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def build_preprocessor(numeric_cols, categorical_cols):
    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(drop="first", handle_unknown="ignore")),
    ])

    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_cols),
            ("cat", categorical_transformer, categorical_cols),
        ],
        remainder="drop",
    )


def build_elastic_net_pipeline(
    numeric_cols,
    categorical_cols,
    l1_ratios,
    alphas,
    n_folds,
    random_state,
    max_iter,
):
    model = ElasticNetCV(
        l1_ratio=l1_ratios,
        alphas=alphas,
        cv=KFold(n_splits=n_folds, shuffle=True, random_state=random_state),
        random_state=random_state,
        max_iter=max_iter,
    )

    return Pipeline([
        ("preprocessor", build_preprocessor(numeric_cols, categorical_cols)),
        ("model", model),
    ])

def clean_feature_names(feature_names):
    return [f.replace("num__", "").replace("cat__", "") for f in feature_names]


def get_model_coefficients(fitted_pipeline):
    feature_names = fitted_pipeline.named_steps["preprocessor"].get_feature_names_out()
    clean_names = clean_feature_names(feature_names)
    coefs = fitted_pipeline.named_steps["model"].coef_
    return clean_names, coefs


def coefficient_signs(feature_names, coefs, tol=1e-12):
    signs = {}
    for feature, coef in zip(feature_names, coefs):
        if coef > tol:
            signs[feature] = 1
        elif coef < -tol:
            signs[feature] = -1
        else:
            signs[feature] = 0
    return signs


def summarize_bootstrap_selection(coef_signs_per_boot, n_boot):
    if coef_signs_per_boot:
        all_features = sorted(set().union(*coef_signs_per_boot))
    else:
        all_features = []

    rows = []
    for feature in all_features:
        signs = [sign_map.get(feature, 0) for sign_map in coef_signs_per_boot]
        selected_count = sum(sign != 0 for sign in signs)
        positive_count = sum(sign > 0 for sign in signs)
        negative_count = sum(sign < 0 for sign in signs)
        zero_count = sum(sign == 0 for sign in signs)

        rows.append({
            "feature": feature,
            "selection_count": selected_count,
            "positive_count": positive_count,
            "negative_count": negative_count,
            "zero_count": zero_count,
        })

    selection_table = pd.DataFrame(rows)
    if selection_table.empty:
        return selection_table

    selection_table["selection_freq"] = selection_table["selection_count"] / n_boot
    selection_table["positive_pct"] = 100 * selection_table["positive_count"] / n_boot
    selection_table["negative_pct"] = 100 * selection_table["negative_count"] / n_boot
    selection_table["zero_pct"] = 100 * selection_table["zero_count"] / n_boot

    selection_table["positive_pct_selected_only"] = np.where(
        selection_table["selection_count"] > 0,
        100 * selection_table["positive_count"] / selection_table["selection_count"],
        np.nan,
    )
    selection_table["negative_pct_selected_only"] = np.where(
        selection_table["selection_count"] > 0,
        100 * selection_table["negative_count"] / selection_table["selection_count"],
        np.nan,
    )

    selection_table["dominant_sign"] = np.select(
        [
            selection_table["positive_count"] > selection_table["negative_count"],
            selection_table["positive_count"] < selection_table["negative_count"],
        ],
        ["positive", "negative"],
        default="mixed",
    )

    selection_table["direction_consistency"] = np.where(
        selection_table["selection_count"] > 0,
        100 * np.maximum(
            selection_table["positive_count"],
            selection_table["negative_count"],
        ) / selection_table["selection_count"],
        np.nan,
    )

    return selection_table.sort_values(
        ["selection_freq", "selection_count", "feature"],
        ascending=[False, False, True],
    ).reset_index(drop=True)


def build_final_coefficient_table(final_model, selection_table, tol=1e-12):
    feature_names, coefs = get_model_coefficients(final_model)
    final_coef_table = pd.DataFrame({
        "feature": feature_names,
        "coef": coefs,
        "abs_coef": np.abs(coefs),
        "final_sign": np.where(
            coefs > tol,
            "positive",
            np.where(coefs < -tol, "negative", "zero"),
        ),
    })

    if selection_table.empty:
        return final_coef_table

    selection_cols = [
        "feature",
        "selection_freq",
        "positive_pct",
        "negative_pct",
        "zero_pct",
        "positive_pct_selected_only",
        "negative_pct_selected_only",
        "dominant_sign",
        "direction_consistency",
    ]
    return final_coef_table.merge(
        selection_table[selection_cols],
        on="feature",
        how="left",
    )


def bootstrap_elastic_net_selection(
    df,
    y_col,
    x_cols,
    numeric_cols,
    categorical_cols,
    l1_ratios=np.arange(0.1, 1.0, 0.1),
    alphas=np.logspace(-3, 1, 100),
    n_boot=500,
    n_folds=5,
    random_state=123,
    max_iter=30000,
):
    use_cols = [y_col] + list(x_cols)
    work = df[use_cols].copy()

    existing_x = list(x_cols)
    existing_num = [c for c in numeric_cols if c in existing_x]
    existing_cat = [c for c in categorical_cols if c in existing_x]

    X = work[existing_x]
    y = work[y_col].to_numpy()

    pipe = build_elastic_net_pipeline(
        numeric_cols=existing_num,
        categorical_cols=existing_cat,
        l1_ratios=l1_ratios,
        alphas=alphas,
        n_folds=n_folds,
        random_state=random_state,
        max_iter=max_iter,
    )

    rng = np.random.default_rng(random_state)
    n = len(work)
    coef_signs_per_boot = []
    boot_meta = []

    for b in range(n_boot):
        idx = rng.choice(np.arange(n), size=n, replace=True)
        model_b = clone(pipe).fit(X.iloc[idx].copy(), y[idx])

        feature_names, coefs = get_model_coefficients(model_b)
        selected_features = [
            feature
            for feature, coef in zip(feature_names, coefs)
            if abs(coef) > 1e-12
        ]

        coef_signs_per_boot.append(coefficient_signs(feature_names, coefs))
        boot_meta.append({
            "bootstrap_id": b + 1,
            "best_l1_ratio": model_b.named_steps["model"].l1_ratio_,
            "best_alpha": model_b.named_steps["model"].alpha_,
            "n_selected": len(selected_features),
            "selected_features": selected_features,
            "selected_features_str": ", ".join(selected_features),
        })

    selection_table = summarize_bootstrap_selection(coef_signs_per_boot, n_boot)
    boot_summary = pd.DataFrame(boot_meta)

    final_model = clone(pipe).fit(X, y)
    final_coef_table = build_final_coefficient_table(final_model, selection_table)

    return {
        "selection_table": selection_table,
        "bootstrap_summary": boot_summary,
        "final_model": final_model,
        "final_coefficients": final_coef_table,
        "n_obs": len(work),
        "x_cols_used": existing_x,
        "numeric_cols": existing_num,
        "categorical_cols": existing_cat,
    }


def infer_variable_types(x_cols, categorical_cols=None, categorical_candidates=None):
    default_categorical_candidates = {
        "sex",
        "education_higher",
        "psych_deficits",
        "drugs_psych",
        "psychoactive_subst_use",
        "meditate",
        "psychedelics_last_month",
        "psychedelics_last_quarter",
    }

    if categorical_candidates is None:
        categorical_candidates = default_categorical_candidates
    else:
        categorical_candidates = set(categorical_candidates)

    if categorical_cols is None:
        categorical_cols = [c for c in x_cols if c in categorical_candidates]
    else:
        categorical_cols = [c for c in categorical_cols if c in x_cols]

    numeric_cols = [c for c in x_cols if c not in categorical_cols]
    return numeric_cols, categorical_cols


def run_elastic_net_pipeline(
    df,
    y_col,
    x_cols,
    categorical_cols=None,
    categorical_candidates=None,
    n_boot=1000,
    n_folds=5,
    random_state=123,
    l1_ratios=np.arange(0.1, 1.0, 0.1),
    alphas=np.logspace(-3, 1, 100),
    max_iter=30000,
):
    inferred_numeric, inferred_categorical = infer_variable_types(
        x_cols=x_cols,
        categorical_cols=categorical_cols,
        categorical_candidates=categorical_candidates,
    )

    res = bootstrap_elastic_net_selection(
        df=df,
        y_col=y_col,
        x_cols=x_cols,
        numeric_cols=inferred_numeric,
        categorical_cols=inferred_categorical,
        l1_ratios=l1_ratios,
        alphas=alphas,
        n_boot=n_boot,
        n_folds=n_folds,
        random_state=random_state,
        max_iter=max_iter,
    )

    return {
        "selection_table": res["selection_table"],
        "bootstrap_summary": res["bootstrap_summary"],
        "final_coefficients": res["final_coefficients"],
    }

