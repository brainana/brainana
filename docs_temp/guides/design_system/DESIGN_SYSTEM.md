# Brainana design system

The single source of truth for the look of the **QC reports** (per-subject and all-subjects)
and the **BrainanaLite notebook** header. The RTD docs and the configuration generator follow
`styleguide_doc.html` instead (see below).

Open **`styleguide_doc.html`** (in this folder) in a browser: its **§14 Brand surfaces** section is
the live reference for these tokens and components. **`brainana-tokens.css`** is the canonical
token + component stylesheet *by intent*.

**What is authoritative in practice.** What ships is the inlined copy: `_REPORT_CSS` in
`reports.py` (whose own comment calls it the "single source of truth for the QC report
styling") is what every report renders with, and nothing generates it from
`brainana-tokens.css`. The two have already drifted (prose measure, below). Treat a change in
either as incomplete until it is mirrored in the other.

## How it's distributed

The tokens are defined once (below) and applied per surface in the way that surface allows:

| Surface | Where the tokens live | Why |
| --- | --- | --- |
| QC report (per subject, `sub-XXX.html`) | inlined in `src/nhp_mri_prep/quality_control/reports.py` as `_REPORT_CSS` (+ the dropdown JS `_REPORT_JS`) | reports are portable single HTML files — no sibling CSS |
| All-subjects report (`all_subjects_report.html`) | `src/nhp_mri_prep/quality_control/dataset_report.py` inlines `_REPORT_CSS + _DATASET_CSS` (and `_REPORT_JS`) | same portability; `_DATASET_CSS` only adds the subject switcher, the Subject / By-step mode pill and subject links, all on `--bn-*` variables |
| Notebook header | inline `style="…"` attributes in `examples/BrainanaLite.ipynb` cell 0 | Colab sanitizes `<style>`/external CSS in markdown cells |
| Style guide (`styleguide_doc.html` §14) | a `.brand`-scoped copy for the previews | keeps brand variables away from the guide's docs chrome |

The **RTD docs** (`docs/*.rst`) and the **configuration generator** (`docs/_static/config_generator.html`, restyled 2026-10-09 to match the docs) are a separate surface and do **not** use the token set: they keep
`sphinx_rtd_theme` with a purple/green accent swap in `docs/_static/custom.css`. Their rules
(palette, diagrams, emphasis, admonitions, figures) live in **`styleguide_doc.html`** §1–13.
The one deliberate borrowing: `custom.css` uses the brand cream `--bn-surface` `#fffddd` (as a
literal) for the sidebar logo header, hover/active rows, the mobile top bar and the group
captions, and the `--bn-bg`/`--bn-border` values for code blocks. Borrowing a value like this is
fine; the docs do not otherwise follow the rules on this page.

When you change a token, update `brainana-tokens.css` here **and** mirror the value into
the surfaces above (they each carry their own copy by necessity).

**Known drift (as of 2026-12-14, documented, not fixed):**

- **Prose measure.** `brainana-tokens.css` says `--bn-measure:760px`; `_REPORT_CSS` ships
  `--bn-measure:960px`. Reports render at 960px.
- **Notebook header** (`examples/BrainanaLite.ipynb` cell 0) uses its own values, not the
  tokens: accent `#fff999` (heading underline, callout left border), borders `#b8b8b8`, muted
  text `#666`, links `rgb(171, 160, 7)`, a `#d8d0a0` border on the Drive callout, and no IBM
  Plex (it inherits the notebook's font). It does share `--bn-bg` `#fffeee` (header card) and
  `--bn-surface` `#fffddd` (inline code chips).

## Tokens

| token | value | role |
| --- | --- | --- |
| `--bn-bg` | `#fffeee` | page background (cream) |
| `--bn-surface` | `#fffddd` | chips, code, nav, sidebars |
| `--bn-inset` | `#ffffff` | inset white panels / report body |
| `--bn-ink` | `#1b1b16` | headings |
| `--bn-text` | `#333333` | body text |
| `--bn-muted` | `#6b6651` | secondary text |
| `--bn-border` | `#e6e1cd` | airy hairlines |
| `--bn-border-mid` | `#cdc9b0` | chips / inputs / figure frames (more definition) |
| `--bn-code-bg` | `#f7f6ef` | inline code + code blocks |
| `--bn-accent` | `#fff27a` | signature yellow — heading underlines, brand chip, hover tints |
| `--bn-link` | `#8a7a00` (hover `#6f6300`) | links / interactive text (accessible mustard) |
| `--bn-ok` | `#3f6b46` on `#eef3ea` / `#cdddc2` | success / pass |
| `--bn-fail` | `#9c4636` on `#f8ece8` / `#e7c8bd` | failure / error |
| `--bn-warn` | `#8a6400` on `#fdf3d6` / `#e6d8a0` | warning |
| radius | card `10px` · inset `8px` · chip `6px` · pill `999px` | |
| font (sans) | `"IBM Plex Sans", system-ui, …` | all reading text |
| font (mono) | `"IBM Plex Mono", ui-monospace, …` | code / paths / values only |
| rhythm | `16px` / line-height `1.5`; paragraphs `16px`; headings `24/16`, line-height `1.25`; prose measure `760px` (the QC reports ship `960px`, see Known drift) | GitHub-calibrated |

## Rules

- **Sans everywhere** (IBM Plex Sans). Monospace is reserved for literal code, file paths,
  and config values. Plex loads via a Google-Fonts `@import` with a system-sans fallback
  (offline reports render in the system font). The notebook header is the exception (no
  Plex; see Known drift).
- **Yellow (`--bn-accent`) is decorative** — heading underlines, the brand chip, hover
  tints. Never used for body text and never to signal state.
- **State uses the semantic green/red/amber**, tuned earthy so they sit with the cream.
- **One interactive accent**: links/interactive text use `--bn-link` (mustard).
- **GitHub-style reading comfort**: the rhythm tokens above (16/1.5, generous heading and
  paragraph spacing, a ~760px prose measure (960px in the shipped reports), light hairlines, calm code blocks) are the
  source of the comfortable feel — not the typeface.

## QC report — surface-specific notes

- **No yellow in dividers** (a deliberate QC choice): section rules are gray
  (`--bn-border-mid`). The brand colour appears only as the `brainana` chip in the top bar.
- **Hierarchy** (simplest-but-clear): section (H1, gray rule) › group (BIDS **chips** like
  `ses-001` `run-1` `task-rest`; subject-level anat → `subject-level`) › T1w/T2w (uppercase
  **eyebrow**) › figure (linked title + optional caption + **borderless** image). No
  indentation — levels read by treatment, not nesting depth.
- **Run status** is calm: neutral card, ink headline, colour only on the badge and a thin
  left border. Three states (`run_status.py`): `.status.ok` (`Pass`), `.status.warn`
  (`Pass with warnings` — the run finished but some tasks failed and were skipped) and
  `.status.fail` (`Fail`, early abort). The input-header findings card (`data_findings.py`)
  reuses the same classes: `warn` for `Action needed`, `ok` for `Repaired`.
- The top bar is a fixed flat bar; multi-group modalities use a native `<details>`
  dropdown closed by a tiny capture-phase script (no jQuery/Bootstrap).

## Components (see `styleguide_doc.html` §14)

`.bn-card` · `.bn-callout` · `.bn-code` / `.bn-tag` · `.bn-btn` (`.ghost`) ·
`.bn-badge` (`.ok` / `.fail` / `.warn`) · `.bn-status` (`.ok` / `.warn` / `.fail`) ·
`.bn-h1` / `.bn-h2` underlines.
