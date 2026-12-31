Existing project update (no source data overwritten).
From project root with .venv active:
  python -m unittest discover -s tests -v
  python -m analysis.prepare_stochastic_inputs
Outputs: model_parameters.json and results/stochastic_inputs/.
The raw Excel stays unchanged; 4042 is excluded solely from gasoline_clean.
LPG uses the sorted empirical sample; its serial dependence is not reproduced.
LCG U=(X+0.5)/m avoids endpoints for inverse CDF. KS is a uniformity diagnostic, not proof of independence.
