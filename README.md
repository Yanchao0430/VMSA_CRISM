# VMSA: Vision Mamba with Spectral Attention for CRISM Hyperspectral Mineral Mapping

VMSA is a spectral-spatial neural network for CRISM hyperspectral mineral mapping. The code provides the model components, diagnostic-prior branch, loss functions, preprocessing utilities, and minimal command-line entry points needed to build experiments on prepared CRISM-style data.

## Repository Structure

```text
crism_unified/        Core model, losses, data utilities, preprocessing, metrics, and splits
configs/              Example CRISM VMSA configuration
scripts/              Training, evaluation, and prediction entry points
examples/             CPU smoke test with random tensors
docs/                 Data preparation and model notes
```

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Optional Mamba selective-scan CUDA extensions may be needed for full-speed training with the Mamba branch. The smoke test is CPU-only and does not require CRISM data.

## Quick Smoke Test

```bash
python examples/smoke_forward.py
```

Expected final line:

```text
VMSA smoke test passed.
```

## Data Preparation

CRISM data are not included in this repository. Prepare scene manifests, label mappings, wavelength files, and any ratioing inputs locally, then update `configs/crism_vmsa_example.yaml` with relative paths in your workspace.

## Training Example

```bash
python scripts/train_crism.py --config configs/crism_vmsa_example.yaml --dry-run
```

Remove `--dry-run` only after connecting the wrapper to a prepared dataset and training protocol.

## Evaluation Example

```bash
python scripts/evaluate_crism.py --config configs/crism_vmsa_example.yaml --checkpoint outputs/model_best.pt --dry-run
```

## Reproducibility Note

The example configuration uses seed 0, patch size 11, upper-convex-hull continuum-removal metadata, an interval-consistency loss weight of 0.04, a pairwise-margin loss weight of 0.025, and a pairwise margin of 0.2.

## Citation

Citation information will be added after publication.

## License

License pending. See `LICENSE_NOTICE.txt`.

## Contact

Please use the repository issue tracker for questions once the project is public.
