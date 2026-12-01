# Agricultural Field Boundary Mapping

Six models for field extent and boundary segmentation from multi-temporal Sentinel-2
([AI4Boundaries](https://jeodpp.jrc.ec.europa.eu/ftp/jrc-opendata/DRLL/AI4BOUNDARIES/)), sharing one data pipeline, loss and evaluation.

Models: `unet_single`, `unet_multidate`, `unet_se`, `unet_cbam`, `cnn_convlstm`, `vit_seg`.

## Usage

```bash
pip install -r requirements.txt

# Data (--max-* 0 = all chips; add --synthetic for an offline test set)
python -m utils.prepare_data --region NL --crop-size 256 \
    --max-train 0 --max-val 0 --max-test 0 --out-dir data/subset_NL_256

# Train + evaluate
python train.py --model unet_se --data-dir data/subset_NL_256 --crop-size 256
python run_all.py --data-dir data/subset_NL_256      # all models + comparison
```

SLURM: `bash slurm_sample/submit_all.sh` (set account/partition and `PY` first).

## Models in your own code

```python
from models import MODELS, MultiDateUNetCBAM   # depends only on PyTorch
net = MultiDateUNetCBAM(in_channels=24)
```

## License

MIT, see [LICENSE](LICENSE).
