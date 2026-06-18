import heapq
import itertools
import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd



DATA_PATH = './data/vr_data.csv'
OUTCOME = 'MEQ4'
BASELINE_TOP_K = 4



def _is_binary_series(series):
    values = set(series.dropna().unique())
    return bool(values) and values.issubset({0, 1, True, False})


def prepare_stage_data(
    df,
    outcome,
    predictors,
    standardize_continuous=True,
    standardize_outcome=True,
):

    data = df[[outcome] + predictors].copy()

    for col in data.columns:
        data[col] = pd.to_numeric(data[col], errors='coerce')

    data = data.dropna(axis=0).copy()

    if standardize_outcome:
        y_sd = data[outcome].std(ddof=1)
        if y_sd != 0 and not np.isnan(y_sd):
            data[outcome] = (data[outcome] - data[outcome].mean()) / y_sd

    if standardize_continuous:
        for col in predictors:
            if _is_binary_series(data[col]):
                continue

            col_sd = data[col].std(ddof=1)
            if col_sd == 0 or np.isnan(col_sd):
                data = data.drop(columns=[col])
            else:
                data[col] = (data[col] - data[col].mean()) / col_sd

    return data



@dataclass
class BMAResult:
    stage_name: str
    n: int
    p_candidates: int
    n_models: int
    pip_table: pd.DataFrame
    coefficient_table: pd.DataFrame
    top_models: pd.DataFrame


def _log_model_prior(k, p, model_prior='uniform_model'):
    if model_prior == 'uniform_size':
        return -math.log(math.comb(p, k))
    if model_prior == 'size_penalty':
        return -math.log(2) * k
    return 0.0


def _log_weight_g_prior_from_r2(r2, n, k, g=None, log_prior=0.0):
    if g is None:
        g = n

    if k == 0:
        return log_prior

    r2 = max(min(float(r2), 0.999999), 0.0)
    log_bf = (
        ((n - k - 1) / 2.0) * np.log(1.0 + g)
        - ((n - 1) / 2.0) * np.log(1.0 + g * (1.0 - r2))
    )
    return log_bf + log_prior


def _ols_subset_metrics_from_crossprod(y, G, gy, yy, tss, subset_idx):
    n = y.shape[0]
    cols = (0,) + tuple(i + 1 for i in subset_idx)
    Gs = G[np.ix_(cols, cols)]
    gys = gy[list(cols)]

    try:
        beta = np.linalg.solve(Gs, gys)
    except np.linalg.LinAlgError:
        beta = np.linalg.lstsq(Gs, gys, rcond=None)[0]

    rank = len(cols)
    rss = float(yy - np.dot(gys, beta))
    rss = max(rss, np.finfo(float).tiny)

    llf = -0.5 * n * (np.log(2.0 * np.pi) + np.log(rss / n) + 1.0)
    bic = -2.0 * llf + np.log(n) * rank
    aic = -2.0 * llf + 2.0 * rank

    r2 = 1.0 - (rss / tss) if tss > 0 else np.nan
    df_resid = n - rank
    r2_adj = np.nan
    if df_resid > 0 and np.isfinite(r2):
        r2_adj = 1.0 - ((n - 1.0) / df_resid) * (1.0 - r2)

    return beta, bic, aic, r2, r2_adj


def run_bma(
    df,
    outcome,
    candidate_predictors,
    stage_name,
    max_predictors=None,
    weight_method: Literal['bic', 'g_prior'] = 'bic',
    model_prior: Literal['uniform_model', 'uniform_size', 'size_penalty'] = 'uniform_model',
    g=None,
    standardize_continuous=True,
    standardize_outcome=True,
    top_n=20,
):
    data = prepare_stage_data(
        df=df,
        outcome=outcome,
        predictors=candidate_predictors,
        standardize_continuous=standardize_continuous,
        standardize_outcome=standardize_outcome,
    )
    candidate_predictors = [col for col in candidate_predictors if col in data.columns]

    n = data.shape[0]
    p = len(candidate_predictors)
    max_k = p if max_predictors is None else min(max_predictors, p)

    y = data[outcome].to_numpy(dtype=np.float64, copy=True)
    X_candidates = data[candidate_predictors].to_numpy(dtype=np.float64, copy=True)
    X_full = np.ascontiguousarray(
        np.column_stack([np.ones(n, dtype=np.float64), X_candidates])
    )

    G = X_full.T @ X_full
    gy = X_full.T @ y
    yy = float(y @ y)
    tss = float(((y - y.mean()) ** 2).sum())

    logw_ref = None
    weight_sum = 0.0
    pip_mass = np.zeros(p, dtype=np.float64)
    beta_mass = np.zeros(p, dtype=np.float64)
    positive_mass = np.zeros(p, dtype=np.float64)
    negative_mass = np.zeros(p, dtype=np.float64)
    zero_mass = np.zeros(p, dtype=np.float64)
    top_heap = []
    n_models = 0

    for k in range(max_k + 1):
        for subset_idx in itertools.combinations(range(p), k):
            beta, bic, aic, r2, r2_adj = _ols_subset_metrics_from_crossprod(
                y=y,
                G=G,
                gy=gy,
                yy=yy,
                tss=tss,
                subset_idx=subset_idx,
            )
            log_prior = _log_model_prior(k=k, p=p, model_prior=model_prior)

            if weight_method == 'g_prior':
                log_weight = _log_weight_g_prior_from_r2(
                    r2=r2,
                    n=n,
                    k=k,
                    g=g,
                    log_prior=log_prior,
                )
            else:
                log_weight = -0.5 * bic + log_prior

            if logw_ref is None:
                logw_ref = log_weight
                scaled_weight = 1.0
                weight_sum = 1.0
            elif log_weight > logw_ref:
                rescale = np.exp(logw_ref - log_weight)
                weight_sum *= rescale
                pip_mass *= rescale
                beta_mass *= rescale
                positive_mass *= rescale
                negative_mass *= rescale
                zero_mass *= rescale
                logw_ref = log_weight
                scaled_weight = 1.0
                weight_sum += 1.0
            else:
                scaled_weight = np.exp(log_weight - logw_ref)
                weight_sum += scaled_weight

            if k > 0:
                idx = np.fromiter(subset_idx, dtype=np.int64, count=k)
                beta_pred = np.asarray(beta[1:], dtype=np.float64)
                pip_mass[idx] += scaled_weight
                beta_mass[idx] += scaled_weight * beta_pred
                positive_mass[idx] += scaled_weight * (beta_pred > 0)
                negative_mass[idx] += scaled_weight * (beta_pred < 0)
                zero_mass[idx] += scaled_weight * (beta_pred == 0)

            subset_names = [candidate_predictors[i] for i in subset_idx]
            model_row = {
                'stage': stage_name,
                'predictors': subset_names,
                'k': k,
                'bic': bic,
                'aic': aic,
                'r2': r2,
                'r2_adj': r2_adj,
                'log_weight': log_weight,
            }

            if len(top_heap) < top_n:
                heapq.heappush(top_heap, (log_weight, n_models, model_row))
            elif log_weight > top_heap[0][0]:
                heapq.heapreplace(top_heap, (log_weight, n_models, model_row))

            n_models += 1

    pip = pip_mass / weight_sum
    beta_unconditional = beta_mass / weight_sum
    beta_conditional = np.divide(
        beta_mass,
        pip_mass,
        out=np.full(p, np.nan, dtype=np.float64),
        where=pip_mass > 0,
    )

    posterior_positive_mass = positive_mass / weight_sum
    posterior_negative_mass = negative_mass / weight_sum
    posterior_zero_mass = zero_mass / weight_sum
    posterior_absent_mass = 1.0 - pip

    positive_given_inclusion = np.divide(
        positive_mass,
        pip_mass,
        out=np.full(p, np.nan, dtype=np.float64),
        where=pip_mass > 0,
    )
    negative_given_inclusion = np.divide(
        negative_mass,
        pip_mass,
        out=np.full(p, np.nan, dtype=np.float64),
        where=pip_mass > 0,
    )
    zero_given_inclusion = np.divide(
        zero_mass,
        pip_mass,
        out=np.full(p, np.nan, dtype=np.float64),
        where=pip_mass > 0,
    )

    dominant_sign = np.where(
        positive_given_inclusion >= negative_given_inclusion,
        '+',
        '-',
    ).astype(object)
    dominant_sign[pip_mass <= 0] = np.nan

    sign_consistency = np.fmax(positive_given_inclusion, negative_given_inclusion)
    sign_consistency[pip_mass <= 0] = np.nan

    pip_table = (
        pd.DataFrame({
            'stage': stage_name,
            'predictor': candidate_predictors,
            'PIP': pip,
        })
        .sort_values('PIP', ascending=False)
        .reset_index(drop=True)
    )

    coefficient_table = (
        pd.DataFrame({
            'stage': stage_name,
            'predictor': candidate_predictors,
            'PIP': pip,
            'beta_unconditional': beta_unconditional,
            'beta_conditional_on_inclusion': beta_conditional,
            'posterior_positive_mass': posterior_positive_mass,
            'posterior_negative_mass': posterior_negative_mass,
            'posterior_zero_mass': posterior_zero_mass,
            'posterior_absent_mass': posterior_absent_mass,
            'positive_given_inclusion': positive_given_inclusion,
            'negative_given_inclusion': negative_given_inclusion,
            'zero_given_inclusion': zero_given_inclusion,
            'dominant_sign': dominant_sign,
            'sign_consistency_given_inclusion': sign_consistency,
        })
        .sort_values('PIP', ascending=False)
        .reset_index(drop=True)
    )

    top_models = pd.DataFrame([
        {
            'stage': row['stage'],
            'model_id': model_id,
            'predictors': row['predictors'],
            'k': row['k'],
            'bic': row['bic'],
            'aic': row['aic'],
            'r2': row['r2'],
            'r2_adj': row['r2_adj'],
            'posterior_model_probability': np.exp(log_weight - logw_ref) / weight_sum,
        }
        for model_id, (log_weight, _, row) in enumerate(
            sorted(top_heap, key=lambda item: item[0], reverse=True)
        )
    ])

    return BMAResult(
        stage_name=stage_name,
        n=n,
        p_candidates=p,
        n_models=n_models,
        pip_table=pip_table,
        coefficient_table=coefficient_table,
        top_models=top_models,
    )


def _stage_max_predictors(
    df,
    outcome,
    candidate_set,
    stage_max_rule,
    baseline_top_k,
    custom_stage_max_predictors=None,
):
    analytic_data = prepare_stage_data(df=df, outcome=outcome, predictors=candidate_set)
    n_stage = analytic_data.shape[0]

    if stage_max_rule == 'same_as_baseline_top_k':
        return baseline_top_k
    if stage_max_rule == 'custom':
        return custom_stage_max_predictors
    return max(1, int(np.floor(n_stage / 6)))


def add_sign_stability_to_bma_result(result):
    sign_cols = [
        'posterior_positive_mass',
        'posterior_negative_mass',
        'posterior_zero_mass',
        'posterior_absent_mass',
        'positive_given_inclusion',
        'negative_given_inclusion',
        'zero_given_inclusion',
        'dominant_sign',
        'sign_consistency_given_inclusion',
    ]

    if set(sign_cols).issubset(result.coefficient_table.columns):
        return result

    raw_results = getattr(result, 'raw_results', [])
    if not raw_results:
        return result

    sign_rows = []
    for predictor in result.pip_table['predictor']:
        positive_mass = 0.0
        negative_mass = 0.0
        zero_mass = 0.0
        inclusion_mass = 0.0

        for row in raw_results:
            if predictor not in row['predictors']:
                continue

            beta = row['params'].get(predictor, np.nan)
            if np.isnan(beta):
                continue

            weight = row['posterior_model_probability']
            inclusion_mass += weight
            positive_mass += weight * (beta > 0)
            negative_mass += weight * (beta < 0)
            zero_mass += weight * (beta == 0)

        if inclusion_mass > 0:
            positive_given_inclusion = positive_mass / inclusion_mass
            negative_given_inclusion = negative_mass / inclusion_mass
            zero_given_inclusion = zero_mass / inclusion_mass
            dominant_sign = '+' if positive_given_inclusion >= negative_given_inclusion else '-'
            sign_consistency = max(positive_given_inclusion, negative_given_inclusion)
        else:
            positive_given_inclusion = np.nan
            negative_given_inclusion = np.nan
            zero_given_inclusion = np.nan
            dominant_sign = np.nan
            sign_consistency = np.nan

        sign_rows.append({
            'predictor': predictor,
            'posterior_positive_mass': positive_mass,
            'posterior_negative_mass': negative_mass,
            'posterior_zero_mass': zero_mass,
            'posterior_absent_mass': 1.0 - inclusion_mass,
            'positive_given_inclusion': positive_given_inclusion,
            'negative_given_inclusion': negative_given_inclusion,
            'zero_given_inclusion': zero_given_inclusion,
            'dominant_sign': dominant_sign,
            'sign_consistency_given_inclusion': sign_consistency,
        })

    result.coefficient_table = result.coefficient_table.merge(
        pd.DataFrame(sign_rows),
        on='predictor',
        how='left',
    )
    return result


def run_staged_bma(
    df,
    outcome,
    baseline_candidates=BASELINE_CANDIDATES,
    hrv_phase_candidates=HRV_PHASE_CANDIDATES,
    hrv_delta_candidates=HRV_DELTA_CANDIDATES,
    baseline_top_k=4,
    baseline_max_predictors=4,
    stage_max_rule: Literal['floor_n_div_6', 'same_as_baseline_top_k', 'custom'] = 'floor_n_div_6',
    custom_stage_max_predictors=None,
    weight_method: Literal['bic', 'g_prior'] = 'bic',
    model_prior: Literal['uniform_model', 'uniform_size', 'size_penalty'] = 'uniform_model',
    g=None,
    use_baseline_top_by: Literal['PIP', 'top_model'] = 'PIP',
):
    baseline_result = run_bma(
        df=df,
        outcome=outcome,
        candidate_predictors=baseline_candidates,
        stage_name='stage_0_baseline',
        max_predictors=baseline_max_predictors,
        weight_method=weight_method,
        model_prior=model_prior,
        g=g,
    )
    baseline_result = add_sign_stability_to_bma_result(baseline_result)

    if use_baseline_top_by == 'top_model':
        selected_baseline = list(baseline_result.top_models.iloc[0]['predictors'])
        if len(selected_baseline) < baseline_top_k:
            for predictor in baseline_result.pip_table['predictor']:
                if predictor not in selected_baseline:
                    selected_baseline.append(predictor)
                if len(selected_baseline) == baseline_top_k:
                    break
        selected_baseline = selected_baseline[:baseline_top_k]
    else:
        selected_baseline = baseline_result.pip_table.head(baseline_top_k)['predictor'].tolist()

    stage1_candidates = list(dict.fromkeys(selected_baseline + hrv_phase_candidates))
    stage1_max = _stage_max_predictors(
        df=df,
        outcome=outcome,
        candidate_set=stage1_candidates,
        stage_max_rule=stage_max_rule,
        baseline_top_k=baseline_top_k,
        custom_stage_max_predictors=custom_stage_max_predictors,
    )
    stage1_result = run_bma(
        df=df,
        outcome=outcome,
        candidate_predictors=stage1_candidates,
        stage_name='stage_1_hrv_phase',
        max_predictors=stage1_max,
        weight_method=weight_method,
        model_prior=model_prior,
        g=g,
    )
    stage1_result = add_sign_stability_to_bma_result(stage1_result)

    stage2_candidates = list(dict.fromkeys(selected_baseline + hrv_delta_candidates))
    stage2_max = _stage_max_predictors(
        df=df,
        outcome=outcome,
        candidate_set=stage2_candidates,
        stage_max_rule=stage_max_rule,
        baseline_top_k=baseline_top_k,
        custom_stage_max_predictors=custom_stage_max_predictors,
    )
    stage2_result = run_bma(
        df=df,
        outcome=outcome,
        candidate_predictors=stage2_candidates,
        stage_name='stage_2_hrv_delta',
        max_predictors=stage2_max,
        weight_method=weight_method,
        model_prior=model_prior,
        g=g,
    )
    stage2_result = add_sign_stability_to_bma_result(stage2_result)

    return {
        'selected_baseline': selected_baseline,
        'stage_0_baseline': baseline_result,
        'stage_1_hrv_phase': stage1_result,
        'stage_2_hrv_delta': stage2_result,
        'settings': {
            'outcome': outcome,
            'baseline_top_k': baseline_top_k,
            'baseline_max_predictors': baseline_max_predictors,
            'stage_max_rule': stage_max_rule,
            'custom_stage_max_predictors': custom_stage_max_predictors,
            'weight_method': weight_method,
            'model_prior': model_prior,
            'g': g,
            'use_baseline_top_by': use_baseline_top_by,
        },
    }


def print_bma_summary(result, n_top=15):
    print(f'\n===== {result.stage_name} =====')
    print(f'N = {result.n}')
    print(f'Candidate predictors = {result.p_candidates}')
    print(f'Fitted models = {result.n_models}')

    print('\nTop predictors by PIP:')
    print(result.pip_table.head(n_top).to_string(index=False))

    print('\nModel-averaged coefficients:')
    print(result.coefficient_table.head(n_top).to_string(index=False))

    print('\nTop models:')
    print(result.top_models.head(10).to_string(index=False))


def combine_coef_tables(staged_results):
    stage_keys = ['stage_0_baseline', 'stage_1_hrv_phase', 'stage_2_hrv_delta']
    return pd.concat(
        [staged_results[key].coefficient_table for key in stage_keys],
        axis=0,
        ignore_index=True,
    )


if __name__ == "__main__":


    df = pd.read_csv(DATA_PATH)

    staged_bma = run_staged_bma(
        df=df,
        outcome=OUTCOME,
        baseline_candidates=BASELINE_CANDIDATES,
        hrv_phase_candidates=HRV_PHASE_CANDIDATES,
        hrv_delta_candidates=HRV_DELTA_CANDIDATES,
        baseline_top_k=BASELINE_TOP_K,
        baseline_max_predictors=BASELINE_TOP_K,
        stage_max_rule='floor_n_div_6',
        weight_method='bic',
        model_prior='uniform_model',
        use_baseline_top_by='PIP',
    )

    all_coef = combine_coef_tables(staged_bma)
    all_coef



    result_columns = ['Feature', 'PIP', 'dominant_sign', 'direction_consistency']

    all_coef = all_coef.rename(
        columns={
            'sign_consistency_given_inclusion': 'direction_consistency',
            'predictor': 'Feature',
        }
    )
    all_coef['dominant_sign'] = all_coef['dominant_sign'].replace({
        '+': 'positive',
        '-': 'negative',
    })
    all_coef['direction_consistency'] = (all_coef['direction_consistency'] * 100).round()

    stage = 'stage_1_hrv_phase'
    all_coef.loc[all_coef['stage'] == stage, result_columns]
