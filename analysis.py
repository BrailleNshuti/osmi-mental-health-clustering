"""Private candidate: aggregate-only exploratory clustering, synthetic by default."""
from dataclasses import dataclass
from pathlib import Path
from itertools import combinations
import csv
import hashlib
import io
import json

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score, davies_bouldin_score
from sklearn.preprocessing import OneHotEncoder

MISSING, UNSURE, NOT_APPLICABLE, OTHER = '__MISSING__', '__UNSURE__', '__NOT_APPLICABLE__', '__OTHER__'

@dataclass(frozen=True)
class Schema:
    employment: str
    core: tuple[str, ...]
    treatment: str
    prior_eligible: str | None = None
    prior_questions: tuple[str, ...] = ()
    age: str | None = None

    @property
    def required(self):
        return (self.employment, *self.core, self.treatment)

    @property
    def allowed(self):
        return (*self.required, *(x for x in (self.prior_eligible, self.age) if x), *self.prior_questions)

    def validate(self):
        if not self.core or len(set(self.allowed)) != len(self.allowed):
            raise ValueError('Schema must define distinct required and optional fields.')
        if self.prior_questions and not self.prior_eligible:
            raise ValueError('Prior question block requires its eligibility field.')

# Verified from source code only. Optional prior-employer fields must be mapped
# from an authorized questionnaire/codebook before real-data analysis.
OSMI_SCHEMA_CANDIDATE = Schema(
    employment='Are you self-employed?',
    core=(
        'Does your employer provide mental health benefits as part of healthcare coverage?',
        'Do you know the options for mental health care available under your employer-provided coverage?',
        'Has your employer ever formally discussed mental health (for example, as part of a wellness campaign or other official communication)?',
        'Would you feel comfortable discussing a mental health disorder with your direct supervisor(s)?',
        'Do you think that discussing a mental health disorder with your employer would have negative consequences?',
        'Do you feel that your employer takes mental health as seriously as physical health?',
    ),
    treatment='Have you ever sought treatment for a mental health issue from a mental health professional?',
    age='What is your age?',
)
SYNTHETIC_SCHEMA = Schema('employment', ('benefits', 'awareness', 'discussion', 'comfort'),
                          'treatment', 'prior_eligible', ('prior_support', 'prior_discussion'), 'age')


def load_reviewed_csv(path, schema, approval):
    """Blocked until an owner-reviewed input-specific rights/privacy manifest exists.

    The manifest is kept outside the repo. Its presence is not a legal determination.
    Do not execute on real OSMI records until the owner authorizes that separate step.
    """
    required_approval = ('source', 'license_review', 'privacy_review', 'sha256')
    if not isinstance(approval, dict) or approval.get('approved') is not True or not all(
            isinstance(approval.get(key), str) and approval[key].strip() for key in required_approval):
        raise PermissionError('Input-specific provenance, rights and privacy approval required.')
    schema.validate()
    # Keep one immutable byte snapshot for approval, header inspection and parsing.
    # Opening the pathname again would allow a path replacement after validation.
    data = Path(path).read_bytes()
    if hashlib.sha256(data).hexdigest() != approval['sha256']:
        raise ValueError('Input checksum does not match the reviewed manifest.')
    with io.TextIOWrapper(io.BytesIO(data), encoding='utf-8-sig', newline='') as stream:
        header = next(csv.reader(stream), [])
    # Detect original duplicate (including whitespace-equivalent) names before pandas renames them.
    normalized = [value.strip() for value in header]
    if not normalized or any(not value for value in normalized) or len(set(normalized)) != len(normalized):
        raise ValueError('Blank or duplicate CSV headers; resolve via an approved codebook mapping first.')
    if normalized != header:
        raise ValueError('Noncanonical CSV headers; explicitly resolve against approved codebook.')
    if not set(schema.required).issubset(header):
        raise ValueError('Required schema fields missing; do not infer fields by column position.')
    allowed = [column for column in schema.allowed if column in header]
    # Materialize only allowlisted columns; the original snapshot is transient memory.
    return pd.read_csv(io.BytesIO(data), encoding='utf-8-sig', usecols=allowed,
                       dtype='string', keep_default_na=False)


def response(value):
    if pd.isna(value) or not str(value).strip():
        return MISSING
    text = str(value).strip().lower()
    if text in {'yes', '1', 'true'}: return 'YES'
    if text in {'no', '0', 'false'}: return 'NO'
    if text in {'unsure', 'maybe', 'not sure', "i don't know", 'i do not know', 'unknown', 'don\'t know'}:
        return UNSURE
    if text in {'n/a', 'not applicable', 'not eligible', 'not asked', 'not in scope'}:
        return NOT_APPLICABLE
    # Do not echo arbitrary free text; codebook review is required for new categories.
    return OTHER


def employed_population(frame, schema):
    schema.validate()
    if frame.columns.duplicated().any() or not set(schema.required).issubset(frame.columns):
        raise ValueError('Input does not meet the approved unique-header schema.')
    codes = frame[schema.employment].map(response)
    selected = frame.loc[codes.eq('NO'), [c for c in schema.allowed if c in frame.columns]].copy()
    if len(selected) < 12:
        raise ValueError('Too few eligible records for exploratory clustering.')
    return selected.reset_index(drop=True), {'total': len(frame), 'employed': len(selected)}


def core_features(population, schema):
    # Every current-employer question contributes equally; no support-score duplication.
    coded = population.loc[:, list(schema.core)].apply(lambda col: col.map(response))
    if coded.eq(OTHER).any().any():
        raise ValueError('Unmapped core response categories; resolve approved questionnaire codebook before modeling.')
    return coded


def diagnostic_features(population, schema):
    extra = pd.DataFrame(index=population.index)
    if schema.age and schema.age in population:
        age = pd.to_numeric(population[schema.age], errors='coerce')
        age = age.where(age.between(15, 90))
        extra['age_band'] = pd.cut(age, [14, 29, 44, 59, 90], labels=['15-29', '30-44', '45-59', '60-90']).astype('string').fillna(MISSING)
    if schema.prior_eligible and schema.prior_eligible in population:
        extra['prior_eligible'] = population[schema.prior_eligible].map(response)
    # Derive only whether the prior-employer block was answered, never use answer contents.
    available = [c for c in schema.prior_questions if c in population]
    if available:
        coded = population[available].apply(lambda col: col.map(response))
        answered = ~coded.isin([MISSING, NOT_APPLICABLE])
        n = answered.sum(axis=1)
        extra['prior_block_presence'] = np.select([n.eq(0), n.eq(len(available))], ['NONE','ALL'], default='PARTIAL')
    return extra


def fit_labels(features, k, seed, pca=False):
    encoded = OneHotEncoder(handle_unknown='ignore', sparse_output=False).fit_transform(features)
    if pca:
        encoded = PCA(n_components=min(3, encoded.shape[1], encoded.shape[0]), random_state=seed).fit_transform(encoded)
    labels = KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(encoded)
    if len(np.unique(labels)) != k:
        raise ValueError('Requested clustering did not yield all clusters; do not interpret this model.')
    return labels, encoded


def label_agreement(labels):
    scores = [float(adjusted_rand_score(a, b)) for a, b in combinations(labels, 2)]
    if not scores: raise ValueError('Need at least two label assignments.')
    return {'pairs': len(scores), 'min_ari': min(scores), 'mean_ari': float(np.mean(scores))}


def seed_stability(features, k, seeds):
    return label_agreement([fit_labels(features, k, seed)[0] for seed in seeds])


def subsample_stability(features, k, seeds, fraction=.8):
    samples = []
    for seed in seeds:
        idx = np.sort(np.random.default_rng(seed).choice(len(features), int(len(features)*fraction), replace=False))
        labels, _ = fit_labels(features.iloc[idx], k, seed)
        samples.append(pd.Series(labels, index=idx))
    scores = []
    for a, b in combinations(samples, 2):
        overlap = a.index.intersection(b.index)
        if len(overlap) >= max(10, 2*k):
            scores.append(float(adjusted_rand_score(a.loc[overlap], b.loc[overlap])))
    return {'pairs': len(scores), 'min_ari': min(scores) if scores else None,
            'mean_ari': float(np.mean(scores)) if scores else None}


def safe_crosstab(labels, values, min_cell=10):
    """Suppress the whole table rather than disclose zero/small complements.

    This is only a conservative screening rule, not anonymization. Missing
    values are explicitly counted and no index alignment can drop rows.
    """
    if type(min_cell) is not int or min_cell < 1:
        raise ValueError('Minimum cell threshold must be a positive integer.')
    groups = pd.Series(labels, name='cluster').reset_index(drop=True)
    observed = pd.Series(values).reset_index(drop=True)
    if len(groups) != len(observed) or groups.empty or groups.isna().any():
        return {'withheld': True}
    # Render nominal categories consistently with the string-valued report keys.
    observed = observed.astype('string').fillna(MISSING)
    tab = pd.crosstab(groups.astype('string'), observed)
    cells = tab.to_numpy()
    if (tab.shape[0] < 2 or tab.shape[1] < 2 or cells.sum() != len(groups)
        or (cells < min_cell).any()):
        return {'withheld': True}
    return {'withheld': False, 'counts': {str(row): {str(col): int(tab.loc[row, col]) for col in tab.columns} for row in tab.index}}


def population_safe(counts, min_cell):
    """Both eligible and excluded counts must meet the disclosure threshold."""
    if type(min_cell) is not int or min_cell < 1:
        raise ValueError('Minimum cell threshold must be a positive integer.')
    return counts['employed'] >= min_cell and counts['total'] - counts['employed'] >= min_cell


def exploratory_report(frame, schema, *, k=2, seeds=(17,29,41), min_cell=10):
    pop, counts = employed_population(frame, schema)
    # Withhold the entire report: emitting any diagnostic table could reveal
    # the eligible count and reconstruct the small excluded complement.
    if not population_safe(counts, min_cell):
        return {'scope':'exploratory aggregate only', 'model_withheld': True}
    X = core_features(pop, schema)
    extra = diagnostic_features(pop, schema)
    if len(seeds) < 2 or not (2 <= k < len(X)):
        raise ValueError('Need at least two seeds and a valid k.')
    labels, encoded = fit_labels(X, k, seeds[0])
    # All results same-sample descriptive: no external clinical or predictive validation.
    cluster_sizes = np.bincount(labels, minlength=k)
    if min(cluster_sizes) < min_cell:
        return {'scope':'exploratory aggregate only', 'model_withheld': True}
    pca_labels, _ = fit_labels(X, k, seeds[0], pca=True)
    diagnostic = {}
    feature_sets = {'demographics_only': ['age_band'],
                    'branching_only': ['prior_eligible', 'prior_block_presence'],
                    'combined': list(extra.columns)}
    for name, requested in feature_sets.items():
        present = [col for col in requested if col in extra]
        if present:
            augmented, _ = fit_labels(pd.concat([X, extra[present]], axis=1), k, seeds[0])
            diagnostic[name] = float(adjusted_rand_score(labels, augmented))
    skip_table = None
    if {'prior_eligible', 'prior_block_presence'} <= set(extra.columns):
        skip_table = safe_crosstab(extra['prior_eligible'], extra['prior_block_presence'], min_cell)
    return {
        'scope':'exploratory aggregate only; not external validation',
        'model_withheld': False, 'population': counts, 'k': k,
        'metrics_in_encoded_space': {'silhouette': float(silhouette_score(encoded, labels)),
                                     'davies_bouldin': float(davies_bouldin_score(encoded, labels))},
        'seed_stability': seed_stability(X, k, seeds),
        'subsample_stability': subsample_stability(X, k, seeds),
        'pca_partition_ari': float(adjusted_rand_score(labels, pca_labels)),
        'diagnostic_augmentation_ari': diagnostic,
        'prior_eligibility_vs_block_presence': skip_table,
        'diagnostic_crosstabs': {col: safe_crosstab(labels, extra[col], min_cell) for col in ('prior_eligible','prior_block_presence') if col in extra},
        'held_out_same_sample_treatment': safe_crosstab(labels, pop[schema.treatment].map(response), min_cell),
    }


def compare_k(frame, schema, candidates=(2, 3, 4, 5, 6), *, seed=17, min_cell=10):
    pop, counts = employed_population(frame, schema)
    if not population_safe(counts, min_cell):
        return [{'k': k, 'withheld': True} for k in candidates]
    X = core_features(pop, schema)
    result = []
    for k in candidates:
        try:
            labels, encoded = fit_labels(X, k, seed)
            if np.bincount(labels, minlength=k).min() < min_cell:
                result.append({'k': k, 'withheld': True})
                continue
            result.append({'k': k, 'withheld': False,
                           'silhouette': float(silhouette_score(encoded, labels)),
                           'davies_bouldin': float(davies_bouldin_score(encoded, labels))})
        except ValueError:
            result.append({'k': k, 'withheld': True})
    return result


def make_synthetic(seed=7, n=180):
    rng = np.random.default_rng(seed)
    latent = rng.integers(0, 2, n)
    def noisy():
        values = np.where(latent ^ (rng.random(n) < .16), 'Yes', 'No').astype(object)
        values[rng.random(n) < .1] = 'Not sure'
        values[rng.random(n) < .05] = None
        return values
    employed = rng.random(n) > .12
    prior = rng.integers(0, 2, n)
    return pd.DataFrame({'employment': np.where(employed, 0, 1), **{c:noisy() for c in SYNTHETIC_SCHEMA.core},
        'prior_eligible': prior, 'prior_support': np.where(prior, 'Yes', None),
        'prior_discussion': np.where(prior, 'Not sure', None), 'age': rng.integers(18, 68, n),
        'treatment': np.where(rng.random(n) < .5, 'Yes','No')})


if __name__ == '__main__':
    # There is deliberately no command-line path to real respondent records.
    fixture = make_synthetic()
    print(json.dumps({'data': 'fictional synthetic engineering fixture',
                      'compare_k': compare_k(fixture, SYNTHETIC_SCHEMA),
                      'report': exploratory_report(fixture, SYNTHETIC_SCHEMA)}, indent=2))
