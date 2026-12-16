# ACM Multimedia Main-Track Working Draft

`main.tex` is an English, anonymous ACM `acmart` draft. `references.bib` holds the bibliography. The previous text-only protocol and audit record are in [`../PAPER_DRAFT.md`](../PAPER_DRAFT.md). The bar charts in this draft are illustrative; there is no visual benchmark or trained visual model in this repository yet. This is not a submission-ready manuscript.

## Build

With a TeX Live or MacTeX installation providing `latexmk`, `acmart`, and BibTeX:

```sh
cd paper
latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
```

Open the `paper/` folder in Codex to edit the project and preview the PDF. Do not include local build files or the repository's Git history in the review artifact.

## Submission Reference

The [ACM Multimedia 2026 main-track CFP](https://2026.acmmm.org/site/cfp-guidelines.html) and [author instructions](https://2026.acmmm.org/site/author-instructions.html) are the provisional reference: 6–8 manuscript pages, up to 2 extra pages for references only, double-blind review, and any optional supplement uploaded separately (50 MB in 2026). If targeting [ACM Multimedia 2027](https://2027.acmmm.org/), use that edition's official rules when available; do not assume the same limits, options, or deadlines. Use the [ACM Policy on Authorship](https://www.acm.org/publications/policies/new-acm-policy-on-authorship) to check and finalize the disclosure for substantive AI-assisted drafting.

## Before Submission

- Implement image-aware verification and repair; create audited relevant-edit and matched-sham pairs with independently checked step and cue labels. Include an unedited natural-image split and verify redistribution permissions.
- Run matched visual baselines, evidence-reward and editor ablations, and diagnostic-message controls. Fill in results with raw counts, paired intervals, format failures, run configurations, and error analysis. Report the text audit and smoke test separately from model comparisons.
- Build with resolved references, verify page limits, and check attribution, generated illustrations, release permissions, and disclosures. Audit PDF metadata, supplement, code bundle, log excerpts, and links for identities. Do not link the author-associated working repository from the submitted PDF or supplement; create a separate anonymized snapshot if the target edition permits it.
