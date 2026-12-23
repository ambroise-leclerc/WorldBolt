# What learned models add

> Scope: see [`../../README.md`](../../README.md). Version described: 0.1.0.
>
> **The workshop contains no learned model today.** Its two predictors are fixed formulas. This
> document records, before the first learned model arrives (ADR-006), what the other documents of
> the file will have to answer then, so that the questions are not discovered afterwards. It
> refers to Regulation (EU) 2024/1689 and to BS/AAMI 34971:2023, the guidance on applying
> ISO 14971 to machine learning; neither was read clause by clause for this note.

## 1. Status

A research workshop with no intended medical purpose is not a medical device (ADR-009). The same
record applies to the AI regulation as the author reads it: a tool used for research and not
placed on the market for a medical purpose is not a high-risk AI system of that regulation. This
is a reading, not an opinion from a lawyer or an authority.

## 2. Questions each learned model will have to answer

| Question | Where the answer will be recorded |
|---|---|
| Which file is the model, exactly? (digest, source, licence of the weights) | SOUP list; printed with every result |
| What was it trained on, and can that data overlap what it is evaluated on here? | This document, one section per model |
| With which plan, backends and precisions was a result computed, and how far is it from the reference? | Stated with every result; SRS requirements REQ-MOD-06, REQ-MOD-07 and REQ-MOD-12 |
| How does it compare with the reference predictors on the same stream? | Reported by the workshop (ADR-005) |
| What does it do on data unlike its training data (another modality, another geometry, noise)? | Scenarios on purpose-built streams; risk file |
| Is a weights file trusted input? (No: REQ-MOD-08) | Security file; risk file |
| What is shown to the user about the model's identity and limits? | Usability file |

## 3. What the present design already settles

- **No leakage by construction.** A model is scored on a frame before it observes it (ADR-005,
  hazard H-02).
- **A baseline is always present** (hazard H-03).
- **Data is labelled by origin** (ADR-010), so results on synthetic, simulated and real data
  cannot be pooled by accident.
- **The same frames can be replayed** through any model (ADR-011).

## 4. What it does not settle

- Measures of clinical relevance. Mean squared error rewards blur.
- Evaluation across subgroups, sites or devices; the bibliography's work on fairness and on drift
  shows why a single figure on a single dataset is not enough.
- Training. Models are trained elsewhere and their weights imported (ADR-006); the workshop
  records nothing about that process itself.
- Reproducibility across backends. The compute engine of ADR-006 trades it for flexibility on
  purpose: results agree within stated tolerances, not bit for bit.
- Data governance for real data: consent, de-identification, retention.
