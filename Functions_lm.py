import itertools
from math import comb

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import shapiro
from sklearn.base import clone
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold
from statsmodels.stats.diagnostic import acorr_breusch_godfrey, het_breuschpagan
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.stattools import durbin_watson


def verify_assumptions(X, model):
    residuals = model.resid

    shapiro_stat, shapiro_p = shapiro(residuals)
    dw_stat = durbin_watson(residuals)
    _, bg_p, _, bg_f_p = acorr_breusch_godfrey(model, nlags=1)
    _, bp_p, _, bp_f_p = het_breuschpagan(residuals, model.model.exog)

    X_vif = sm.add_constant(X, has_constant="add")
    vif_df = pd.DataFrame({
        "Predictor": X_vif.columns,
        "VIF": [
            variance_inflation_factor(X_vif.values, i)
            for i in range(X_vif.shape[1])
        ],
    })
    vif_df = vif_df[vif_df["Predictor"] != "const"].reset_index(drop=True)

    assumption_tests = pd.DataFrame([{
        "Shapiro_W": shapiro_stat,
        "Shapiro_p": shapiro_p,
        "Durbin_Watson": dw_stat,
        "BG_p": round(bg_p, 3),
        "BG_F_p": round(bg_f_p, 3),
        "BP_p": round(bp_p, 3),
        "BP_F_p": round(bp_f_p, 3),
    }])

    return assumption_tests, vif_df


def bootstrap_lm_coefficients(
    data,
    y_col,
    x_cols,
    n_boot=1000,
    alpha=0.05,
    random_state=42,
    add_intercept=True,
):
    rng = np.random.default_rng(random_state)
    df = data[[y_col] + x_cols].dropna().copy()

    y = df[y_col].to_numpy()
    X = df[x_cols].copy()
    if add_intercept:
        X = sm.add_constant(X, has_constant="add")

    model = sm.OLS(y, X).fit()
    coef_names = list(X.columns)
    boot_coefs = np.full((n_boot, len(coef_names)), np.nan)
    boot_r2 = np.full(n_boot, np.nan)

    for i in range(n_boot):
        idx = rng.choice(df.index, size=len(df), replace=True)
        boot_df = df.loc[idx]

        y_boot = boot_df[y_col].to_numpy()
        X_boot = boot_df[x_cols].copy()
        if add_intercept:
            X_boot = sm.add_constant(X_boot, has_constant="add")

        boot_model = sm.OLS(y_boot, X_boot).fit()
        boot_coefs[i, :] = boot_model.params.reindex(coef_names).to_numpy()
        boot_r2[i] = boot_model.rsquared

    boot_coefs_df = pd.DataFrame(boot_coefs, columns=coef_names).dropna()
    boot_r2 = pd.Series(boot_r2).dropna()

    rows = []
    for name in coef_names:
        values = boot_coefs_df[name].to_numpy()
        prop_le_zero = np.mean(values <= 0)
        prop_ge_zero = np.mean(values >= 0)

        rows.append({
            "term": name,
            "beta_original": model.params[name],
            "se_classical": model.bse[name],
            "p_classical": model.pvalues[name],
            "boot_mean": np.mean(values),
            "boot_sd": np.std(values, ddof=1),
            "ci_lower_percentile": np.quantile(values, alpha / 2),
            "ci_upper_percentile": np.quantile(values, 1 - alpha / 2),
            "p_boot_empirical": min(2 * min(prop_le_zero, prop_ge_zero), 1.0),
            "sign_stability": max(np.mean(values > 0), np.mean(values < 0)),
        })

    r2_summary = {
        "r2_original": model.rsquared,
        "r2_boot_mean": boot_r2.mean(),
        "r2_ci_lower_percentile": boot_r2.quantile(alpha / 2),
        "r2_ci_upper_percentile": boot_r2.quantile(1 - alpha / 2),
    }

    return model, pd.DataFrame(rows), boot_coefs_df, r2_summary


def _fit_r2(df, y_col, x_cols):
    X = df[x_cols].to_numpy()
    y = df[y_col].to_numpy()
    model = LinearRegression().fit(X, y)
    return r2_score(y, model.predict(X))


def standardized_beta(df, y_col, x_cols, target_var):
    X = df[x_cols].to_numpy()
    y = df[y_col].to_numpy()

    model = LinearRegression().fit(X, y)
    coef_map = dict(zip(x_cols, model.coef_))

    sx = df[target_var].std(ddof=1)
    sy = df[y_col].std(ddof=1)
    if sy == 0 or np.isnan(sx) or np.isnan(sy):
        return np.nan

    return coef_map[target_var] * sx / sy


def _iter_subsets(items):
    items = list(items)
    for r in range(len(items) + 1):
        yield from itertools.combinations(items, r)


def lmg_for_variable(df, y_col, predictors, target_var):
    if target_var not in predictors:
        return np.nan

    other_predictors = [p for p in predictors if p != target_var]
    n_predictors = len(predictors)
    lmg = 0.0

    for subset in _iter_subsets(other_predictors):
        subset = list(subset)
        subset_size = len(subset)
        weight = 1 / (n_predictors * comb(n_predictors - 1, subset_size))
        r2_without = 0.0 if subset_size == 0 else _fit_r2(df, y_col, subset)
        r2_with = _fit_r2(df, y_col, subset + [target_var])
        lmg += weight * (r2_with - r2_without)

    return lmg


def _adjusted_r2(r2, n, p):
    if n <= p + 1:
        return np.nan
    return 1 - (1 - r2) * (n - 1) / (n - p - 1)


def evaluate_model_sets_cv_r2(
    df,
    y_col,
    model_sets,
    model=None,
    n_splits=5,
    n_repeats=500,
    random_state=123,
):
    if model is None:
        model = LinearRegression()

    rng = np.random.default_rng(random_state)
    rows = []

    for model_name, x_cols in model_sets.items():
        x_cols = list(x_cols)
        data = df[[y_col] + x_cols].dropna().copy()

        y = data[y_col].to_numpy(dtype=float)
        X = data[x_cols].to_numpy(dtype=float)
        n = len(y)
        p = len(x_cols)

        if n <= p + 1 or n < n_splits:
            rows.append({
                "model": model_name,
                "R2": np.nan,
                "R2_adjusted": np.nan,
                "R2_CV": np.nan,
                "R2_CV_SD": np.nan,
            })
            continue

        fitted_model = clone(model).fit(X, y)
        r2 = r2_score(y, fitted_model.predict(X))
        r2_cv_repeats = np.full(n_repeats, np.nan)

        for r in range(n_repeats):
            cv_seed = int(rng.integers(0, 2**32 - 1))
            kf = KFold(n_splits=n_splits, shuffle=True, random_state=cv_seed)
            yhat_oof = np.full(n, np.nan)

            for train_idx, test_idx in kf.split(X):
                fitted_cv_model = clone(model).fit(X[train_idx], y[train_idx])
                yhat_oof[test_idx] = fitted_cv_model.predict(X[test_idx])

            r2_cv_repeats[r] = r2_score(y, yhat_oof)

        rows.append({
            "model": model_name,
            "R2": r2,
            "R2_adjusted": _adjusted_r2(r2, n, p),
            "R2_CV": np.nanmean(r2_cv_repeats),
            "R2_CV_SD": np.nanstd(r2_cv_repeats, ddof=1),
        })

    results = pd.DataFrame(rows)
    cols_to_round = ["R2", "R2_adjusted", "R2_CV", "R2_CV_SD"]
    results[cols_to_round] = results[cols_to_round].round(3)
    return results

