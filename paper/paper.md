---
title: 'sentiment-lens: A Python package for validated LLM measurement of social sentiment and perceptions'
tags:
  - Python
  - large language models
  - text classification
  - computational social science
  - prevalence estimation
  - YouTube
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

Researchers increasingly ask large language models (LLMs) to label text: is this comment about
the economy, and is it for or against something? Those labels are then counted, and the counts
become findings. But a model's labels are measurements with errors, and a share computed from
them is biased whenever the model misses some true cases and wrongly tags others.

`sentiment-lens` is a Python package and command-line toolkit that takes social media comments
from collection to a reported share with an honest interval. It collects YouTube comments,
labels each one with a topic (here, the "harm domain" a comment engages) and a stance, using a
cloud LLM, a local open-weight model or a keyword list. It then scores those labels against a
hand-coded gold set, corrects the headline shares for the model's measured errors, and exports
the results. Every labelling run writes a record of exactly how the labels were produced, so two
runs can be compared and a published figure can be traced back to its prompt, model and
settings. The package was built for the New Economics Foundation's study of online discussion
of extreme wealth [@nef2026perceptions; @nef2026methodology].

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
3. **The instrument is a set of choices.** Prompt wording, worked examples, the model, the
   temperature and the number of votes all change the labels. Unless each choice is recorded, a
   result cannot be reproduced or compared.

`sentiment-lens` is for researchers, including those in policy organisations and think tanks,
who need to report the prevalence of views or topics in a large body of online comments. It is
designed for users who are comfortable with the command line and CSV files. It does not require
Python programming unless the user wants to add a model backend.

# State of the field

Lexicon and fine-tuned sentiment tools such as VADER [@hutto2014vader] and the TweetEval and
TweetNLP models [@barbieri2020tweeteval; @camachocollados2022tweetnlp] give a polarity score for
each text. They measure tone, not a stance toward a named subject, and they do not estimate the
error of a corpus-level share. Topic models such as BERTopic [@grootendorst2022bertopic] find
themes without a predefined coding frame, which suits exploration but not a pre-registered
taxonomy that has to be checked against human coders.

Packages exist for the statistical step on its own. `ppi_py` implements prediction-powered
inference [@angelopoulos2023prediction; @angelopoulos2023ppiplusplus]. The `dsl` R package
implements design-based supervised learning for social-science uses of LLM labels
[@egami2023using]. QuaPy collects quantification methods for estimating class prevalence
[@moreo2021quapy]. Each of these expects the user to arrive with labels and a gold set already
built.

`sentiment-lens` was built rather than assembled from these tools because the project needed the
whole chain to share one definition of every label and one record of every choice: the same
taxonomy text reaches the model, the keyword baseline and the scorer; the gold sample's
inclusion probabilities flow into every weight; and the bootstrap resamples the corpus and the
gold set together, clustered by video. It reimplements the Rogan-Gladen and PPI point estimators
for this design (stratified gold draws with Horvitz-Thompson weights and a video-clustered
bootstrap) rather than adding a dependency, and it reports PPI as a check on the lead estimate.
Users who need other quantification methods can pass its labelled output to QuaPy or `ppi_py`.

# Software design

The package is a chain of command-line stages (`slens-collect`, `slens-classify`,
`slens-validate`, `slens-evaluate`, `slens-report` and others). Each stage reads a CSV and writes
a CSV, so any stage can be inspected, replaced or rerun without the others. The main design
choices are these.

- **Judges are interchangeable specs.** A judge is named by a short spec, such as `keyword`, a
  local `gemma:` model served by Ollama, or a cloud `anthropic:`, `openai:` or `google:` model.
  Model backends are optional extras. A missing backend disables that arm of a comparison
  rather than breaking the run, so the full test suite runs with no API key and no network.
- **Every run is recorded.** Each labelling run writes `<output>.run.json` with the model and
  its digest, the SHA-256 of every prompt, the worked examples, the temperature and the number
  of votes. The response cache is keyed on the same settings, so a change to any of them cannot
  silently reuse old answers.
- **Validation is built in, not bolted on.** The gold sample is drawn stratified by story and
  provisional category, with a cap on how much of it any one video can supply. Each gold row
  carries its inclusion probability, and every score and correction weights it by the inverse
  [@horvitz1952generalization]. Agreement between coders is reported as Cohen's kappa or
  Krippendorff's alpha [@cohen1960coefficient; @hayes2007answering], and worked examples used in
  the prompt are excluded from scoring.
- **Corrections refuse rather than mislead.** The lead estimator is Rogan-Gladen
  [@rogan1978estimating], with a 95% interval from a bootstrap that resamples videos
  [@field2007bootstrapping] in the corpus and the gold set together. It returns no number when
  the model carries too little signal (true positive rate minus false positive rate below 0.05)
  or when the corrected share falls outside 0 to 1. The PPI estimate is reported beside it as a
  check, and the observed share is always reported with both.
- **Stability is measured, not assumed.** One vote at temperature 0 cannot show whether a label
  is stable. Runs can take several votes at a set temperature, and the scorecard reports the
  share of comments whose votes disagree.
- **Comment data never enters the repository.** Comment text, ids and author hashes are personal
  data under UK GDPR. Collectors hash authors with a secret salt kept outside the repository.
  Cloud judges refuse to start unless an environment variable names the provider as an approved
  external processor. A check in continuous integration fails the build if a tracked file looks
  like comment data. Tests and examples use invented comments.

The harm taxonomy and keyword list are kept in one module and one YAML file, so a change to a
category reaches every judge and the scorer at once. <!-- TODO: if the taxonomy is made
configurable before submission (e.g. a --taxonomy file), say so here; reviewers will ask how to
reuse the package on another topic. -->

# Research impact statement

`sentiment-lens` produced the results in the New Economics Foundation's reports on online
discussion of extreme wealth [@nef2026perceptions; @nef2026methodology]. The package labelled
83,532 YouTube comments posted under news coverage of four stories: private jets, the killing of
a health-insurance executive, Elon Musk's purchase of Twitter, and reporting on billionaires'
taxes. It scored each labelling approach against a hand-coded gold set of 693 comments, compared
a cloud LLM, a local open-weight model [@gemma2024gemma2], a keyword baseline and VADER on the
same gold set, and produced the corrected shares and intervals reported in those papers.
<!-- TODO: add any further users, talks or integrations; JOSS weighs evidence of use beyond
the original project. -->

The package documentation (<https://new-economics-foundation-nef.github.io/sentiment-lens/>)
includes a quickstart that runs end to end on invented comments, with no API key and no
network.

# AI usage disclosure

<!-- TODO: confirm this matches how the code was actually written before submission. -->
Generative AI coding assistants (Anthropic's Claude) were used to write and refactor parts of
the code, tests and documentation, and to draft this paper. All AI-generated code was reviewed
by the authors and checked by the automated test suite, which runs in continuous integration on
every pull request. The statistical methods were checked against their published definitions
and against worked examples in the documentation. LLMs are also a subject of the software: the
package uses them as labelling judges, and it exists to measure and correct their errors.

# Acknowledgements

The Extreme Wealth Line project was funded by Patriotic Millionaires UK. We thank Kamran
Malekzai and Abhijay Sood of the New Economics Foundation for hand-coding the gold set, and
colleagues at the New Economics Foundation and PolicyEngine for their review.
<!-- TODO: confirm funder wording and names with NEF. -->

# References
