# Privacy-first exploratory clustering: OSMI 2016 coursework

Educational study of aggregate answer geometry among employed technology-survey
respondents, not a population segmentation, medical diagnosis, employee
assessment, or individual HR recommendation. The default CLI and notebook run
only invented synthetic data.

## Synthetic verification (no network or real data)

Python 3.13.9 tested, with `numpy==2.3.5`, `pandas==2.3.3`,
`scikit-learn==1.7.2` in the local environment.

```sh
python -m pip install -r requirements.txt
python -m unittest -v
python analysis.py
```

The synthetic entry point runs all configured diagnostic features on fictional
records. It does not publish or store respondent-level data. A Windows/Linux
GitHub Actions workflow is configured to run only these synthetic checks and
the CLI on Python 3.13; hosted CI and Linux execution are not claimed here.
The listed direct dependencies are pinned; transitive dependencies are not
fully locked. No real-data performance result is implied.

## Optional reviewed local real-data evaluation

The [current OSMH/OSMI research page](https://www.osmhhelp.org/research.html)
explicitly licenses the 2016 raw survey/report under
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The
[publisher-linked Kaggle dataset](https://www.kaggle.com/osmi/mental-health-in-tech-2016),
v2 2019-11-17, provides the canonical single CSV at SHA-256
`0bec458b0724cc375a17eb2db0204a9f7a786260441cf702eec210d92bd4ae4d`.
The original publisher domain is no longer a trusted acquisition route.
Dataset attribution and licensing are distinct from the project code.
CC permissions do not determine health-data privacy, consent, secondary use or
lawfulness; appropriate input-specific rights/privacy/retention review and
explicit owner authorization remain required. Do not distribute raw data,
identifiers or the full Kaggle archive.

A separately gated evaluator supports the exact authorized canonical CSV from a
private path outside the repo, or single-file official v2 acquisition in memory.
No dataset is written to disk by the evaluator. Neither mode runs unless both
the deliberate authorization flag and an explicit acquisition choice are passed.
The flag is an operator acknowledgment, not a legal determination.
Keep the aggregate output in an existing private directory outside the Git
repository and source-code folder (including extracted source archives). Choose
a **new filename** for each run: no input, prior report, symlink or hard-link
alias is overwritten. A complete report is flushed to a temporary file before
no-clobber publication via a hard link. Filesystems without hard-link support
fail closed; no non-atomic overwrite fallback is used. Use a user-controlled
private directory, not an adversarially writable directory. File ACL/permission behavior depends
on the platform and filesystem; private-directory control is required
independently of the exclusive no-clobber check.

```sh
python evaluate_official_csv.py --authorized-local-evaluation --csv /private/authorized-osmi.csv --out /private/osmi-aggregate.json
# Alternatively, after explicit source/privacy review:
python evaluate_official_csv.py --authorized-local-evaluation --official-v2 --out /private/osmi-aggregate.json
```

The exact byte digest and 63 physical source columns are verified from the same
in-memory byte snapshot before allowing
only necessary structured fields. Two duplicate explanation headers (positions
38 and 40) are distinguished by surrounding questionnaire question and both
excluded, not silently mangled. Unknown categories exclude entire features rather
than guessing; missing, unsure, negative and not applicable stay separate.
No treatment, free text, demographics, network/device metadata, individual
predictions, raw labels, embeddings, small-cell counts or model artifacts are
emitted. Code checks output schema, plausible population counts, metric domains
and suppression rules. A small or zero eligible/excluded complement withholds
the generic report and refuses the official aggregate output rather than
expose reconstructable counts. Generic crosstabs count missing values explicitly
and suppress any table with zero/small cells or a uniform dimension. These
checks do not prove anonymous or valid results: complementary queries and
external information still require independent disclosure review.

Historical real-data aggregate results are not distributed in this release.
This is not a reproduction of older full-feature
coursework or validation of a latent mental-health construct. A separate
official codebook for the omitted questions and dependent prior-employer skip
block could not be established. Synthetic planted-cluster checks establish engineering
behavior on invented fixtures, not representativeness or validity of a
mental-health construct. No clinical/causal claim or individual use.

Coursework provenance: IU International University of Applied Sciences, original
2016 OSMI survey analysis; the synthetic and reviewed aggregate pipeline is a
corrected engineering demonstration with explicit scope. Preserve the source
attribution, describe changes, and observe applicable CC BY-SA conditions when
sharing source/adapted material. No unapproved real-data or derived record
redistribution.

## Repository provenance

Original educational project by Braille Nshuti Rusingiza. This is a new,
source-only repository prepared from the reviewed project implementation;
historical records and materials remain private. The privacy and correctness
maintenance was AI-assisted. No historical results, original commit-history
continuity, or further data-use rights are claimed for this replacement.
