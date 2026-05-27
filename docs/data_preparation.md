# Data Preparation

This repository does not distribute CRISM cubes, label maps, public hyperspectral benchmark data, checkpoints, or generated result files.

A prepared experiment should provide:

- a scene manifest listing local scene files and label maps;
- a label mapping table for canonical class IDs;
- wavelength metadata for the spectral bands;
- train/validation/test split settings;
- optional same-column ratioing inputs if the diagnostic-prior branch is used.

Update `configs/crism_vmsa_example.yaml` with relative paths in your own workspace.
