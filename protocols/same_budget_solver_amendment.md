# Amendment to the same-budget analysis (same_budget_comparators.py)

Written on 10 Dec 2026 after review of the first version. Applies to the matched 50-label comparisons only; PAME, PAME-L,
logistic stacking, the label draws, the bootstrap streams and the French split are unchanged.

1. Unrestricted pooled logistic calibration (PLC) is solved with the exact profiled solver already used for the monotone
   variant (same objective: L2 penalty one half the squared slope, C = 1, unpenalised intercept), instead of scikit-learn
   lbfgs at its default tolerance (1e-4). Effect: differences up to 0.0055 Macro-F1 in single draws where both fits have a
   positive slope disappear; the French PLC now equals the monotone PLC.
2. Monotone PLC with a zero slope (5 of 540 draws: EN 2, PL 3) returns a constant probability; ties are now broken by the
   pooled score U (perturbation 1e-10 times the standardised score), so the flagged items follow PAME's ranking instead of
   file or resample order. The map stays monotone non-decreasing in U; Brier scores change by < 1e-9.
3. Fixed-capacity precision and recall use each method's own ranking. For PAME-L and the monotone PLC this is U, as in the
   R8 protocol; for the unrestricted PLC it is U or its reverse according to the sign of the slope, which departs from the
   protocol (pooled ranking) only in the 5 draws with a negative slope.

Outputs: outputs/comparators_summary.csv, outputs/comparators_draws.csv (main targets; PAME-L reproduced against the archived tables by
r7.verify_reproduction), outputs/french_mlma/comparators_summary.csv, outputs/french_mlma/comparators_draws.csv, outputs/french_mlma/fr_label_free.csv (identical to the first version).
Derived: outputs/regret_without_greek.csv (regret_without_greek.py), outputs/french_mlma/fr_reference_points.csv (french_reference_points.py).
Run: CUDA_VISIBLE_DEVICES='' python same_budget_comparators.py --pipeline <rerun/pipeline> --out outputs --workers 9 (5 min 50 s);
     python same_budget_comparators.py --pipeline <rerun/pipeline> --out French --fresh <work/r8_fr/fr_scores.npz> --fresh-only --workers 1 (3 min 21 s).
