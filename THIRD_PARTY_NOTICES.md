# Third-party provenance

## ReChorus

This repository is based on https://github.com/THUwangcy/ReChorus at commit
`c164ec4303cc20ddcfbd1b57de366a481811d1e5` (master). Its MIT license, copyright
notice, original files and original README (`README.upstream.md`) are retained.
New course files use the Reader / Model / Runner abstraction of that framework.
SASRecCE and GRU4RecCE adapt the corresponding upstream model classes; the
original classes are not replaced. CourseRunner changes training to full-catalog
cross entropy and replaces the upstream evaluation filtering policy.

## BSARec

Yehjin Shin, Jeongwhan Choi, Hyowon Wi, Noseong Park. *An Attentive Inductive Bias
for Sequential Recommendation beyond the Self-Attention.* AAAI 2024, 8984–8992.
https://doi.org/10.1609/aaai.v38i8.28747

The model is implemented from the paper and checked against the authors' public
implementation at https://github.com/yehjin-shin/BSARec, commit
`c80bdc0f1a889b78fe9a27e2058389cc84caea84`. No license was declared in that source
repository at inspection. Its source files are not copied into this distribution.
The course implementation notes reference details and differences explicitly.

## Data

Grocery files originate from the above fixed ReChorus repository and its Amazon
preprocessing workflow. MovieLens-1M originates from GroupLens:
https://files.grouplens.org/datasets/movielens/ml-1m.zip . See its unmodified README
saved by the preparation script at `data/MovieLens_1M/SOURCE_README.txt` for the
dataset use conditions. In particular, MovieLens data must not be redistributed
without separate permission. The shareable source-code ZIP omits all datasets;
the preparation script retrieves and processes them for the user locally.

Model code licenses do not grant additional rights to underlying datasets.

## Dependency provenance

PyTorch, NumPy, pandas, SciPy, tqdm, matplotlib and pytest retain their respective
licenses. They are installed through normal package distribution and are not
vendored. The validated CPU environment and tested workflows are documented in
`VERIFICATION.md`; CUDA execution on the user's RTX 5070 is a separate validation.
