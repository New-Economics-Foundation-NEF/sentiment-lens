---
title: 'sentiment-lens: A Python package for validated LLM measurement of social sentiment and perceptions'
tags:
  - Python
  - large language models
  - text classification
  - computational social science
  - prevalence estimation
  - social media
authors:
  # TODO: agree author order and the full author list with Jamie Titus-Glover before submission.
  - name: Vahid Ahmadi
    orcid: 0000-0000-0000-0000  # TODO: add ORCID
    corresponding: true
    affiliation: 1
  - name: Jamie Titus-Glover
    orcid: 0000-0000-0000-0000  # TODO: add ORCID
    affiliation: 2
affiliations:
  - name: PolicyEngine, United Kingdom
    index: 1
  - name: New Economics Foundation, United Kingdom
    index: 2
date: 9 December 2026
bibliography: paper.bib
---

# Summary

Large language models (LLMs) are now widely used to label text by topic and stance (whether a
comment is for or against something), and the counts of those labels are reported as findings
about public opinion. But a model's labels contain mistakes: it misses some comments that belong
in a category and wrongly tags others. A share counted from those labels is therefore off, by an
amount nobody knows until it is measured.

`sentiment-lens` is a Python package and command-line toolkit that takes social media comments
from collection to a reported share with an honest interval (\autoref{fig:pipeline}). It
collects YouTube and Reddit comments and labels each one with a topic (here, the "harm domain" a
comment engages) and a stance, using a cloud LLM, a local open-weight model or a keyword list. It
then scores those labels against comments coded by people (the gold set), corrects the headline
shares for the model's measured errors, and exports the results. Every labelling run writes a
record of how the labels were produced, so two runs can be compared and a published figure can be
traced back to its prompt, model and settings. The package was built for the New Economics
Foundation's study of online discussion of extreme wealth [@nef2026perceptions;
@nef2026methodology].

![The `sentiment-lens` pipeline. Comments are collected and frozen, labelled by a model, and
scored against a hand-coded gold sample; the measured errors are then used to correct the share
in the full corpus. Each stage is a command-line tool.\label{fig:pipeline}](pipeline.png){ width=100% }

# Statement of need

LLMs now match or beat crowd workers on many annotation tasks [@gilardi2023chatgpt;
@tornberg2023chatgpt], and computational social scientists use them widely [@ziems2024can].
The step that is easy to skip is the one between "the model labelled these comments" and "this
share of comments takes this view". Three problems sit in that gap:

1. **Labels are not results until they are validated.** A model can give the same answer every
   time and still be wrong. Accuracy has to be measured against people, on comments drawn from
   the same corpus.
2. **Shares inherit the model's errors.** If a model has 80% recall and a 10% false positive
   rate for a category, the share it reports is not the true share. The bias can be corrected
   [@rogan1978estimating; @angelopoulos2023prediction], but only if the error rates are measured
   and their uncertainty is carried into the interval.
3. **The instrument is a set of choices.** Prompt wording, worked examples, the model and the
   number of votes all change the labels. Unless each choice is recorded, a result cannot be
   reproduced or compared.

`sentiment-lens` is for researchers, including those in policy organisations and think tanks,
who need to report the prevalence of views or topics in a large body of online comments. It is
designed for users who are comfortable with the command line and CSV files. Running the pipeline
needs no Python programming; changing the coding frame currently means editing one Python module
and one YAML file.

# State of the field

Lexicon and fine-tuned classifiers such as VADER [@hutto2014vader] and the TweetEval and TweetNLP
models [@barbieri2020tweeteval; @camachocollados2022tweetnlp] give each text a polarity label, or
a stance label toward a fixed set of targets. Topic models such as BERTopic
[@grootendorst2022bertopic] find themes without a predefined coding frame, which suits
exploration but not a taxonomy that has to be checked against human coders. None of these
measures the error of a corpus-level share or corrects for it.

Other packages handle the statistical step on its own (\autoref{tab:compare}). ReadMe estimates
category proportions directly from a hand-coded sample [@hopkins2010method]. QuaPy collects
quantification methods, including adjusted classify-and-count, which is the Rogan-Gladen
correction [@moreo2021quapy]. `ppi_py` implements prediction-powered inference
[@angelopoulos2023prediction; @angelopoulos2023ppiplusplus], and the `dsl` R package implements
design-based supervised learning for social-science uses of LLM labels [@egami2023using]. Each
expects the user to arrive with labels and a gold set already built.

: Comparison of `sentiment-lens` with related tools. "Corrects shares" means the tool turns
model labels and a gold set into a bias-corrected prevalence estimate with an
interval.\label{tab:compare}

| Tool | Language | Labels text | Gold-set validation | Corrects shares | Records each run |
|---|---|---|---|---|---|
| VADER | Python | Lexicon | No | No | No |
| TweetNLP | Python | Fine-tuned models | No | No | No |
| BERTopic | Python | Topic discovery | No | No | No |
| ReadMe | R | No | Uses hand-coded sample | Yes | No |
| QuaPy | Python | Own classifiers | Uses labelled data | Yes | No |
| `ppi_py` | Python | No | Uses gold set | Yes | No |
| `dsl` | R | No | Uses gold set | Yes | No |
| `sentiment-lens` | Python | LLM, local model or keywords | Draws, codes and scores it | Yes | Yes |

`sentiment-lens` was built rather than assembled from these tools because the study needed the
whole chain to work as one design. The same taxonomy text reaches the model, the keyword baseline
and the scorer. The gold sample's inclusion probabilities flow into every weight. And every
interval comes from a bootstrap that resamples videos in the corpus and the gold set together,
because comments under one video are not independent. That joint, clustered resampling and the
evidence checks described below are not available in `ppi_py` or `dsl`, so the package implements
the Rogan-Gladen estimator and the basic PPI mean estimator for this design. Users who need other
methods can pass its labelled output to QuaPy, ReadMe, `ppi_py` or `dsl`.

# Software design

The package is a chain of command-line stages (`slens-collect`, `slens-classify`,
`slens-validate`, `slens-evaluate`, `slens-report` and others). Each labelling and analysis stage
reads a CSV and writes a CSV, so any stage can be inspected, replaced or rerun without the others.
The main design choices are these.

- **Judges are interchangeable specs.** A judge is named by a short spec: `keyword`, a pinned
  local `gemma` model or any `ollama:<model>`, or a cloud `anthropic:`, `openai:` or `google:`
  model. Model backends are optional extras. A missing backend disables that arm of a comparison
  rather than breaking the run, so the full test suite runs with no API key and no network.
  Large cloud runs can go through the Anthropic batch API, with a cost cap.
- **Every run is recorded.** Each labelling run writes `<output>.run.json` with the judge spec
  and model name (and, for the local Gemma arm, the model build and digest), the SHA-256 of every
  prompt, the worked examples and the number of votes. The response cache is keyed on the same
  settings, so a change to any of them cannot silently reuse old answers. For cloud models, whose
  sampling cannot be fixed, the cache is the record that makes a run repeatable.
- **Validation is built in.** The gold sample can be stratified by story and provisional
  category, with a cap on how much of it any one video can supply. Each gold row carries its
  inclusion probability, and every score and correction weights it by the inverse
  [@horvitz1952generalization]. Disagreements between coders are settled by majority with the rest
  flagged for review, and agreement is reported as Cohen's or Fleiss' kappa or Krippendorff's
  alpha [@cohen1960coefficient; @hayes2007answering]. Worked examples used in the prompt are
  excluded from scoring.
- **Corrections refuse rather than mislead.** The lead estimator is Rogan-Gladen
  [@rogan1978estimating], with a 95% interval from the joint bootstrap
  [@field2007bootstrapping]. It returns no number when the model carries too little signal (true
  positive rate minus false positive rate below 0.05), when the corrected share falls outside 0 to
  1, when the gold set has fewer than 10 effective positives or fewer than 2 videos, or when more
  than 5% of bootstrap draws cannot be computed. The PPI estimate is reported beside it as a
  check, and the observed share is always reported with both.
- **Stability is measured, not assumed.** One vote at temperature 0 cannot show whether a label
  is stable. Runs can take several votes per comment (for the local model, at a set temperature
  that becomes part of the arm's name and cache key), and the scorecard reports the share of
  comments whose votes disagree.
- **Comment data is kept out of the repository.** Comment text, ids and author hashes are
  personal data under UK GDPR. Collectors hash authors with a secret salt kept outside the
  repository. Cloud judges refuse to start unless an environment variable names the provider as
  an approved external processor. A check in continuous integration fails the build if a tracked
  file looks like comment data. Tests and examples use invented comments.

The harm taxonomy and keyword list are kept in one module and one YAML file, so a change to a
category reaches every judge and the scorer at once. <!-- TODO: if the taxonomy is made
configurable before submission (e.g. a --taxonomy file), say so here and in the statement of
need; reviewers will ask how to reuse the package on another topic. -->

# Research impact statement

`sentiment-lens` produced the results in the New Economics Foundation's reports on online
discussion of extreme wealth [@nef2026perceptions; @nef2026methodology]. The package labelled
83,532 YouTube comments posted under news coverage of four stories: private jets, the killing of
a health-insurance executive, Elon Musk's purchase of Twitter, and reporting on billionaires'
taxes. It scored each labelling approach against a hand-coded gold set of 693 comments, compared
a cloud LLM, a local open-weight model [@gemma2024gemma2], a keyword baseline and VADER on the
same gold set, and produced the corrected shares and intervals reported in those papers. Because
the comments are personal data, they are not published; the figures can be checked against the
two reports. <!-- TODO: add the report URLs once published, and any further users, talks or
integrations; JOSS weighs evidence of use beyond the original project. -->

The package documentation (<https://new-economics-foundation-nef.github.io/sentiment-lens/>)
includes a quickstart that runs end to end on invented comments, with no API key and no
network.

# AI usage disclosure

<!-- TODO: confirm this matches how the code was actually written before submission. -->
Generative AI coding assistants (Anthropic's Claude) were used to write and refactor parts of
the code, tests and documentation, and to draft this paper. All AI-generated code was reviewed
by the authors. It is checked by a test harness of about 1,400 checks that runs with no model and
no network in continuous integration on every pull request. The correction methods were checked
against their published definitions and against the worked numerical examples in the
documentation. LLMs are also a subject of the software: the package uses them as labelling
judges, and it exists to measure and correct their errors.

# Acknowledgements

The Extreme Wealth Line project was funded by Patriotic Millionaires UK. We thank Kamran
Malekzai and Abhijay Sood of the New Economics Foundation for hand-coding the gold set, and
colleagues at the New Economics Foundation and PolicyEngine for their review.
<!-- TODO: confirm funder wording and names with NEF. -->

# References
