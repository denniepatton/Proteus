Released Proteus models. Each model is a state dict (<name>.pt) with its architecture beside it (<name>.json);
`python -m proteus predict --model <name>` loads the pair.

production_model               every labelled cohort; the default, for new samples
manuscript_model               the TDS training set only; every evaluation in the manuscript
manuscript_model_no-seq        TDS, without the promoter sequence
manuscript_model_only-seq      TDS, promoter sequence alone
manuscript_model_scalars-only  TDS, regional and reference scalars alone
manuscript_model_signals-only  TDS, promoter signal tracks with the reference scalars
manuscript_model_signals-tss   TDS, promoter signal tracks with the TSS and reference scalars
manuscript_model_point         TDS, full inputs with a deterministic point head

A model is released by copying results_training/<experiment>/full_train/final_model.pt and model_config.json here.
Weights are tied to the Triton outputs and the stored encoding described in docs/inputs_and_stores.md.
