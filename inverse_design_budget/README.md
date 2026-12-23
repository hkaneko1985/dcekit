# Allocating a limited simulation budget between direct inverse design and surrogate screening

Hiromasa Kaneko, Meiji University. Supplementary material S2, release 1.2.
This is the data and software companion, not a copy of the article.
The full study analyses deterministic target-matching lists, not adaptive
Bayesian optimization. See DESIGN.md for what was chosen before the two
additional systems were scored. That document is an internal note, not a
registration. The full budget-grid analysis is exploratory.

Version 1.2 adds a standard-library verification script, citation metadata
and corrections to the documentation. It preserves the data, figure files
and scientific outputs of 1.1. It is not a new validation cohort. Version
1.1 retained the original simulation records and added a post hoc
analysis of fixed lists: surrogate reranking, direct-only controls,
full-list errors, first-check residuals and tolerance sensitivity.
There are no new simulator runs in this addition. The counts of verified
designs, not hardware-dependent timings, are the measures of effort.

## Verify the deposited snapshot

Extract this archive to a new directory. From that directory, run:

    python verify_release.py

On Windows, you can also use `py -3.12 verify_release.py`. This first
step needs only Python and reads the original files without changing them.
It checks every listed SHA-256 digest, the paired success counts and the
stopping identity. Expected last line: PASS: inverse_design_budget 1.2.
The manifest does not list itself. If a file has changed, re-extract a
clean copy before testing. Use a separate copy for computations.

For the scientific scripts use Python 3.12 (tested with 3.12.16 on Linux)
in a clean environment. Run
from the extracted root, without Python's -O flag. Check file hashes before
regenerating anything (optional Linux command: sha256sum -c SHA256SUMS).

    python -m pip install -r requirements.txt
    python verify_tables.py
    python validate.py
    python audit_lists.py

These read-only checks use stored simulator outputs, stopping histories and
reference counts. The third script independently reconstructs the matched
one-slot results and both displaced successes from the raw lists and responses.
They do not reproduce the clock speed of the original host.
Make a second extraction for all reruns: generating scripts replace outputs.
For a quick regeneration of the new study's aggregates and figures:

    python score.py
    python extras.py
    python plots.py
    python paired_analysis.py
    python distribution_plots.py
    python validate.py

The main check at tolerance 0.5 and budget 5 uses 322 of 768 evaluation
requests after allowing reuse of known conditions. Screen solves 256 in 767
calls, Point7 first 265 in 712, Pair first 268 in 689. Pair last has the same
268 successes but takes 767 calls. Reranking those same lists using only
the fitted forward model takes 743 calls. On the 188 transfer requests unmet by
reuse, Pair first solves 170 versus 168 with Screen. One Pair proposal is a
cap, not an obligation. No new data were measured for the concrete example.

## Regenerate simulation results

Run these commands in order in a separate extraction. Scripts may use up to
five workers. Keep the reference copy of timed.csv: elapsed times change with
hardware and load. Fits and rankings can change with numerical libraries.

    python systems.py
    python compare.py
    python verify.py
    python summarize.py
    python replay.py
    python branches.py
    python symmetry.py
    python confirm.py
    python hold.py
    python alternate.py
    python order.py
    python verify_tables.py
    python extend.py
    python score.py
    python extras.py
    python repeat.py
    python plots.py
    python paired_analysis.py
    python distribution_plots.py
    python validate.py
    python audit_lists.py

## Reading the data

- Table 1 and Section 3: systems.py and extend.py. Files data/Ds_r.csv
  have 120 training rows and 48 external targets, indexed from zero within
  split. System s and draw r together identify the design. Table 1 gives
  bounds in column order. D1: residence time, two temperatures, concentration,
  heat transfer; conversion, temperature, heat removal. D6: temperature,
  annealing time, mobility prefactor, gradient coefficient, grain count;
  mean diameter, surviving count, boundary density, size variation. D8:
  hot/cold inlet temperatures, hot/cold capacity rates, conductance; hot/cold
  outlet temperatures and duty. D9: two feed concentrations, site inventory,
  two affinities; two liquid concentrations and occupied fraction.
- Table 2: draws 0–3 for D1 and D6 only. runs/ stores the development
  plans and results; methods.csv, attempts.csv, overlap.csv and replay.csv
  summarize single-source and mixed policies. The earlier two-system
  holdout (draws 4–7) is retained in holdout/. The primary comparison at
  that stage used Point7. The transfer test on D8 and D9 used Pair.
- Table 3 and Figs. 1–3: draws 4–7 of D1, D6, D8 and D9. extension/ contains
  setup (model size, direct supply and machine-dependent timings),
  near (minimum scaled error), lists (target, method, requested quota, actual
  supply, ten ordered identifiers), inputs and outputs. Identifiers index
  rows starting at 0 within a draw. The output of each distinct design
  is shared only for scoring the frozen lists. Draws 4–7 are labelled 1–4
  within each system in Fig. 3. Sorption denotes binary adsorption.
- quota_records.csv: one row per target, tolerance, budget and rule;
  checks and late are the early-stop counts with direct proposals first
  and last, respectively. base_hit and base_checks refer to Screen;
  saved is base_checks minus checks. quota_summary.csv includes All (four
  systems) and New (D8 and D9). paired_draws.csv, attribution.csv and
  resampling.csv give the paired analyses. plots.py creates Figures 1–3
  in artwork/ as PDF and PNG.
- Table 4, Figure 4, Tables S4–S5 and Figure S1: paired_analysis.py refits
  the forward model, verifies the screen candidates and reconstructs the
  comparisons from frozen outputs. distribution_plots.py uses the resulting
  profiles and counts. See paired/ below. Run both from this directory.
- Serial implementation check: repeat.py performs fresh runs. timed.csv records seconds
  per stage and timed_checks.csv records each actual evaluation. Three
  counterbalanced runs of each method are timing repeats, not new targets.
- S1: archive/ supplies the older five-system audit and six-system forward
  and optimization comparisons. Run check_targets.py, check_forward.py and
  audit_summary.py from inside archive/ to audit those data. This does not
  rerun the earlier optimization or the original archived simulators.
  In particular, see archive/bo_pairwise_summary.csv for the six-system
  tests in S1, Section S4.3. The source release had a broader scope; its
  archived data are not additional samples in the 322-target comparison.
  catalogue.csv covers the measured exercise. branches.csv,
  branch_candidates.csv and symmetry.csv cover the square-law diagnostic.
- Earlier code labels: Absolute = Point; Absolute7/Point7 = Point-7;
  Transition = Pair; Search = Multistart; One = one anchor; Shuffle = random
  pairs. Original DCEKit numbering is retained. No D5 study is required.

## Paired files (post hoc)

Join on system, draw and target within paired/. Draws 4–7 and targets 0–47
retain their original indices. The 322 targets all failed reuse at 0.5.
Except in the inverse-only control, Point7 and Pair refer to one-slot
mixed lists, not to pure inverse policies. The mixed lists contain five
designs including screened alternatives. Screen is forward-only.

- matched.csv gives each list minimum, inverse supply (0–5), inverse-only
  success, signed change in success and stopping counts. profiles.csv sorts
  the three minima and two paired differences separately (Figure 4).
- controls.csv compares the inverse proposals alone, Screen and a one-slot
  mix. Groups overlap: early is D1/D6 and late is D8/D9. Full5 and short
  use each inverse model's own supply. No direct design counts as failure
  for that generator alone. Table S4 is conditional, not a randomized test.
- predictions.csv indexes the original five designs by slot (1–5) and
  candidate_id (zero-based within extension/inputs and outputs). Predicted
  ranks use only the fitted surrogate; ties preserve the original order.
  roles.csv separates passes by source. For a fallback, direct_rank = 0.
- orders.csv and cumulative.csv contain passes by each check and total
  checks, with 5 checks charged on failure. Ranked reorders the complete
  five, unlike the budget grid which changes list construction.
- fixed_targets.csv changes only acceptance, never reuse. The 188 transfer
  requests are held fixed even at thresholds other than 0.5.
- responses.csv contains target and simulated values, scale and signed
  residuals by slot and response (one-based, in the order listed above).
  response_bins.csv counts only the first slot; bins include the lower
  boundary but not the upper one. The pooled 1,015 components per policy
  are not independent. Temperature differences use kelvin.

## Citation, sources and attribution

Suggested record title: Allocating a limited simulation budget between
direct inverse design and surrogate screening: data and code.
Use the DOI of this particular release from its Zenodo landing page when
available. Neither of the following upstream sources identifies this release.

The implementation adapts parts of H. Kaneko's DCEKit, *Evidence-gated
extrapolation: reference implementation*, v1.1.0, revision
ebc3138c22358b11e56a6f6700435223a2a698cb (MIT; see LICENSE):
https://github.com/hkaneko1985/dcekit/tree/ebc3138c22358b11e56a6f6700435223a2a698cb/evidence_gated_extrapolation

Previously obtained simulation tables and the processed concrete split
are in archive/. Its DATA_LICENSE.md preserves the original upstream notice;
references there to data/raw/ and the simulator source files describe the
upstream DCEKit tree, not this release. I.-C. Yeh, Concrete Slump Test (2007),
UCI Machine Learning Repository, https://doi.org/10.24432/C5FG7D
(CC BY 4.0, https://creativecommons.org/licenses/by/4.0/). This release
uses a processed split of 72 calibration and 21 evaluation mixtures with
a split column, not the full source dataset. No third-party simulator
software is redistributed. ChatGPT and Codex (OpenAI) assisted with study
design, code, analysis, figure scripting and writing. Figures are plotted
from the recorded data; their numerical sources and scripts are included.
