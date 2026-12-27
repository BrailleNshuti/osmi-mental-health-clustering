"""Private one-shot OSMI v2 aggregate evaluation. No raw CSV written to disk."""
import argparse
import csv
import hashlib
import io
import itertools
import json
import math
import os
import tempfile
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score, davies_bouldin_score
from threadpoolctl import threadpool_limits

from analysis import OSMI_SCHEMA_CANDIDATE, OTHER, response, fit_labels, label_agreement

NAME = "mental-heath-in-tech-2016_20161114.csv"
URL = "https://www.kaggle.com/api/v1/datasets/download/osmi/mental-health-in-tech-2016/" + NAME + "?datasetVersionNumber=2"
SHA = "0bec458b0724cc375a17eb2db0204a9f7a786260441cf702eec210d92bd4ae4d"
PRIOR = "Do you have previous employers?"
ALIASES = ("benefits", "coverage_options", "formal_discussion", "supervisor_comfort", "negative_consequences", "employer_parity")
SEEDS = (17, 29, 41)
KS = (2, 3, 4, 5, 6)
MIN_CELL = 10
FIXED_TEXT = {
    "source": "official OSMI 2016 Kaggle v2; verified SHA256",
    "scope": "local aggregate-only descriptive geometry; no clinical or causal interpretation",
    "mapping_rule": "existing literal candidate categories; NaN/nan treated as CSV missing sentinel; entire feature withheld on unmapped category; no category answers/counts logged",
    "treatment": "not materialized; held out",
    "prior_employer": "binary direct eligibility diagnostic only; codebook for dependent skip block unavailable",
}
STATUSES = {
    "mapping blocker: fewer than two fully mapped predeclared features",
    "restricted exploratory baseline, not a validated research finding",
}

# Predeclared scope: only six direct current-employer questions with previously
# reviewed literal mapping. Unmapped responses exclude a whole feature, not rows.
# No demographic features, treatment field, or previous-employer answers used.
# Prior eligibility may be added *only* as an aggregate sensitivity diagnostic.
def download_csv():
    with urllib.request.urlopen(URL, timeout=30) as r:
        if urllib.parse.urlparse(r.url).scheme != "https":
            raise ValueError("Non-HTTPS acquisition refused.")
        archive = r.read(2_000_001)
    if len(archive) > 2_000_000:
        raise ValueError("Unexpected archive size.")
    with zipfile.ZipFile(io.BytesIO(archive)) as z:
        if z.namelist() != [NAME] or z.getinfo(NAME).file_size != 1_104_203:
            raise ValueError("Not the expected single CSV member.")
        data = z.read(NAME)
    return data


def parse_checked_csv(data):
    if len(data) != 1_104_203:
        raise ValueError("Unexpected canonical CSV byte count.")
    if hashlib.sha256(data).hexdigest() != SHA:
        raise ValueError("Checksum mismatch.")
    header = next(csv.reader(io.TextIOWrapper(io.BytesIO(data), encoding="utf-8-sig", newline="")))
    if len(header) != 63 or len(set(header)) != 62:
        raise ValueError("Unexpected column shape.")
    if [i for i, h in enumerate(header, 1) if h == "Why or why not?"] != [38, 40]:
        raise ValueError("Unexpected duplicate positions.")
    # Verified adjacent source headers define these two distinct free-text
    # explanations. Rename before parsing then explicitly OMIT both.
    if "physical health issue" not in header[36] or "mental health issue" not in header[38]:
        raise ValueError("Duplicate-question context changed.")
    header[37] = "__physical_interview_explanation_excluded__"
    header[39] = "__mental_interview_explanation_excluded__"
    schema = OSMI_SCHEMA_CANDIDATE
    allow = [schema.employment, *schema.core, PRIOR]
    if not set(allow).issubset(header):
        raise ValueError("Required structured source header missing.")
    frame = pd.read_csv(io.BytesIO(data), names=header, header=0, usecols=allow,
                        dtype="string", keep_default_na=False,
                        na_values=["NaN", "nan"])
    if len(frame) != 1433:
        raise ValueError("Unexpected record count.")
    return frame


def safe_sizes(labels, k):
    return int(np.bincount(labels, minlength=k).min()) >= MIN_CELL


def safe_report(X, k):
    labels, encoded = fit_labels(X, k, SEEDS[0])
    if not safe_sizes(labels, k):
        return None, {"withheld": True}
    out = {"withheld": False,
           "silhouette_encoded": round(float(silhouette_score(encoded, labels)), 4),
           "davies_bouldin_encoded": round(float(davies_bouldin_score(encoded, labels)), 4)}
    # Permute features independently; this is a geometry null, not a population test.
    shuffled = pd.DataFrame({
        col: np.random.default_rng(SEEDS[0] + i).permutation(X[col].to_numpy())
        for i, col in enumerate(X.columns)
    })
    null_labels, null_encoded = fit_labels(shuffled, k, SEEDS[0])
    if safe_sizes(null_labels, k):
        out["shuffled_silhouette"] = round(float(silhouette_score(null_encoded, null_labels)), 4)
    else:
        out["shuffled_silhouette"] = "withheld"
    alt_labels = [fit_labels(X, k, seed)[0] for seed in SEEDS]
    if all(safe_sizes(y, k) for y in alt_labels):
        out["seed_ari"] = {key: round(value, 4) for key, value in label_agreement(alt_labels).items()}
    else:
        out["seed_ari"] = "withheld"
    subsets = []
    for seed in SEEDS:
        idx = np.sort(np.random.default_rng(seed).choice(len(X), int(len(X)*0.8), replace=False))
        lab, _ = fit_labels(X.iloc[idx], k, seed)
        if not safe_sizes(lab, k):
            subsets = []
            break
        subsets.append(pd.Series(lab, index=idx))
    scores = []
    for a, b in itertools.combinations(subsets, 2):
        overlap = a.index.intersection(b.index)
        if len(overlap) >= 10:
            scores.append(adjusted_rand_score(a.loc[overlap], b.loc[overlap]))
    out["subsample_ari"] = (
        {"pairs": len(scores), "min": round(float(min(scores)), 4), "mean": round(float(np.mean(scores)), 4)}
        if scores else "withheld"
    )
    pca = PCA(n_components=min(3, encoded.shape[1], encoded.shape[0]), random_state=SEEDS[0]).fit_transform(encoded)
    out["same_labels_pca_silhouette"] = round(float(silhouette_score(pca, labels)), 4)
    return labels, out


def evaluate(data):
    frame = parse_checked_csv(data)
    schema = OSMI_SCHEMA_CANDIDATE
    employment = frame[schema.employment].map(response)
    if employment.eq(OTHER).any():
        raise ValueError("Unmapped employment categories; eligibility cannot be verified.")
    eligible = frame.loc[employment.eq("NO")].reset_index(drop=True)
    if len(eligible) < MIN_CELL or len(frame) - len(eligible) < MIN_CELL:
        raise ValueError("Population complement requires independent disclosure review.")
    coded = eligible[list(schema.core)].apply(lambda col: col.map(response))
    included = [c for c in schema.core if not coded[c].eq(OTHER).any()]
    coverage = dict(zip(ALIASES, [c in included for c in schema.core]))
    report = {
        "source": FIXED_TEXT["source"],
        "scope": FIXED_TEXT["scope"],
        "source_rows": len(frame),
        "eligible_employed_rows": len(eligible),
        "mapping_coverage_by_predeclared_feature": coverage,
        "mapping_rule": FIXED_TEXT["mapping_rule"],
        "treatment": FIXED_TEXT["treatment"],
        "prior_employer": FIXED_TEXT["prior_employer"],
        "versions": {"numpy": np.__version__, "pandas": pd.__version__, "scikit-learn": sklearn.__version__},
        "seeds": SEEDS,
        "minimum_cluster_size": MIN_CELL,
        "results": {},
    }
    if len(included) < 2:
        report["status"] = "mapping blocker: fewer than two fully mapped predeclared features"
        return report
    X = coded[included]
    prior = eligible[PRIOR].map(response)
    prior_ok = not prior.eq(OTHER).any()
    report["prior_eligibility_mapping_complete"] = bool(prior_ok)
    for k in KS:
        try:
            labels, summary = safe_report(X, k)
            if labels is not None and prior_ok:
                aug, _ = fit_labels(X.assign(prior_eligibility=prior), k, SEEDS[0])
                summary["prior_eligibility_augmentation_ari"] = (
                    round(float(adjusted_rand_score(labels, aug)), 4)
                    if safe_sizes(aug, k) else "withheld"
                )
            report["results"][str(k)] = summary
        except ValueError:
            report["results"][str(k)] = {"withheld": True, "reason": "degenerate model or invalid geometry"}
    report["status"] = "restricted exploratory baseline, not a validated research finding"
    return report


def validate_aggregate_output(report):
    """Fail closed if result schema contains unexpected counts, rows or text."""
    allowed_top = {
        "source", "scope", "source_rows", "eligible_employed_rows",
        "mapping_coverage_by_predeclared_feature", "mapping_rule", "treatment",
        "prior_employer", "versions", "seeds", "minimum_cluster_size", "results",
        "status", "prior_eligibility_mapping_complete",
    }
    required_top = allowed_top - {"prior_eligibility_mapping_complete"}
    if (type(report) is not dict or not required_top.issubset(report)
        or set(report) - allowed_top
        or any(report.get(key) != value for key, value in FIXED_TEXT.items())
        or type(report.get("status")) is not str or report["status"] not in STATUSES):
        raise ValueError("Unexpected output field or text.")
    if (any(type(report[key]) is not int or report[key] < MIN_CELL
            for key in ("source_rows", "eligible_employed_rows"))
        or report["eligible_employed_rows"] > report["source_rows"]):
        raise ValueError("Unsafe population count.")
    if report["source_rows"] - report["eligible_employed_rows"] < MIN_CELL:
        raise ValueError("Population complement requires independent disclosure review.")
    versions = report["versions"]
    if type(versions) is not dict or set(versions) != {"numpy", "pandas", "scikit-learn"} or any(
        not isinstance(v, str) or not v.replace(".", "").isdigit() for v in versions.values()
    ):
        raise ValueError("Unexpected version metadata.")
    if (type(report["seeds"]) not in (tuple, list)
        or tuple(report["seeds"]) != SEEDS
        or any(type(seed) is not int for seed in report["seeds"])
        or type(report["minimum_cluster_size"]) is not int
        or report["minimum_cluster_size"] != MIN_CELL):
        raise ValueError("Unexpected evaluation metadata.")
    if "prior_eligibility_mapping_complete" in report and type(report["prior_eligibility_mapping_complete"]) is not bool:
        raise ValueError("Unexpected prior eligibility metadata.")
    coverage = report["mapping_coverage_by_predeclared_feature"]
    if type(coverage) is not dict or set(coverage) != set(ALIASES) or any(type(v) is not bool for v in coverage.values()):
        raise ValueError("Unexpected feature coverage output.")
    results = report["results"]
    if type(results) is not dict or set(results) - {str(k) for k in KS}:
        raise ValueError("Unexpected k output.")
    bounded = {"silhouette_encoded", "shuffled_silhouette",
               "same_labels_pca_silhouette"}
    nested = {"seed_ari": ("min_ari", "mean_ari"),
              "subsample_ari": ("min", "mean")}
    max_pairs = math.comb(len(SEEDS), 2)

    def scalar(value):
        # Avoid overflow converting arbitrary large integral values into floats.
        return type(value) in (float, int) and (type(value) is int or math.isfinite(value))

    def score(value):
        return scalar(value) and -1 <= value <= 1

    def ari(value):
        # sklearn 1.7 bounds adjusted_rand_score to [-0.5, 1].
        return scalar(value) and -0.5 <= value <= 1

    def suppressed(value):
        return type(value) is str and value == "withheld"

    for k, result in results.items():
        if type(result) is not dict or type(result.get("withheld")) is not bool:
            raise ValueError("Missing suppression flag.")
        if result["withheld"] and set(result) - {"withheld", "reason"}:
            raise ValueError("Withheld model must not emit metrics.")
        if not result["withheld"] and report["eligible_employed_rows"] < int(k) * MIN_CELL:
            raise ValueError("Insufficient eligible population for the unwithheld clusters.")
        for key, value in result.items():
            if key == "withheld":
                continue
            if (key == "reason" and result["withheld"] and type(value) is str
                and value == "degenerate model or invalid geometry"):
                continue
            if key in bounded and (score(value) or suppressed(value)):
                continue
            if key == "prior_eligibility_augmentation_ari" and (ari(value) or suppressed(value)):
                continue
            if key == "davies_bouldin_encoded" and ((scalar(value) and value >= 0) or suppressed(value)):
                continue
            if key in nested:
                if suppressed(value):
                    continue
                lo, mean = nested[key]
                if (type(value) is dict and set(value) == {"pairs", lo, mean}
                    and type(value["pairs"]) is int and 1 <= value["pairs"] <= max_pairs
                    and (key != "seed_ari" or value["pairs"] == max_pairs)
                    and ari(value[lo]) and ari(value[mean]) and value[lo] <= value[mean]):
                    continue
            raise ValueError("Unsafe metric output.")


def write_new_report(destination, output):
    """Publish complete JSON atomically without replacing any pre-existing path.

    A hard link is created only after the adjacent temporary file is flushed.
    No overwrite fallback on filesystems that lack hard-link support.
    """
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n",
                                         dir=destination.parent, prefix=".osmi-report-",
                                         suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(output, stream, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        # Unlike os.replace(), link() fails if the destination appeared meanwhile.
        os.link(temporary, destination)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Authorized local aggregate-only OSMI v2 evaluation")
    parser.add_argument("--authorized-local-evaluation", action="store_true",
                        help="Confirm source rights/privacy/purpose/retention review; not a legal determination.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--csv", type=Path, help="Local canonical v2 CSV outside the repository.")
    source.add_argument("--official-v2", action="store_true",
                        help="Acquire only official v2 CSV in memory, no persistent dataset.")
    parser.add_argument("--out", type=Path, required=True, help="Private aggregate JSON destination.")
    args = parser.parse_args(argv)
    if not args.authorized_local_evaluation:
        parser.error("Explicit input-specific rights and privacy review required.")
    here = Path(__file__).resolve().parent
    repo = next((p for p in (here, *here.parents) if (p / ".git").exists()), None)
    # Resolve the parent once; a source archive without .git must also stay clean.
    if not args.out.parent.is_dir():
        parser.error("Choose an existing private output directory.")
    destination = args.out.parent.resolve() / args.out.name
    if destination.resolve().is_relative_to(here) or (
        repo is not None and destination.resolve().is_relative_to(repo)
    ):
        parser.error("Keep real aggregate output outside the repository and code folder.")
    # Refuse every existing path (including hard-link aliases and broken symlinks).
    # This avoids reading the input or downloading anything for an invalid output.
    if os.path.lexists(destination):
        parser.error("Choose a new private output filename; existing paths are never overwritten.")
    if args.csv:
        if not args.csv.is_file():
            parser.error("Choose an existing private canonical CSV file.")
        if args.csv.resolve().is_relative_to(here) or (
            repo is not None and args.csv.resolve().is_relative_to(repo)
        ):
            parser.error("Keep canonical source data outside the repository and code folder.")
        with args.csv.open("rb") as stream:
            data = stream.read(1_104_204)
    else:
        data = download_csv()
    with threadpool_limits(limits=1):
        output = evaluate(data)
    validate_aggregate_output(output)
    try:
        write_new_report(destination, output)
    except OSError:
        parser.error("Could not create a new aggregate output; no existing destination was replaced.")
    print("Aggregate-only evaluation complete; restricted report written.")


if __name__ == "__main__":
    main()
