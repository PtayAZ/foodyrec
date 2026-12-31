"""Report TMLP's seeds against validation baselines, without test scoring.

Seeds, epochs and image budget are arguments (defaults 42 43 44 / 300 / 5) instead of
being hard-coded. Output: reports/<scope>/comparisons/tmlp_validation_*; the historical
TMLP_VALIDATION.* files are left untouched.
"""
from foodyrec.analysis.model_comparison import main

if __name__ == '__main__':
    main(include_tmlp=True)
