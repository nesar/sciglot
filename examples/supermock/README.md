# SuperMock v3 galaxies (simulated lightcone)

Data: the supermock3d viewer subsample (github.com/nesar/supermock3d, `data/`): 305,330 SPHEREx-bright galaxies with
SED (500), 118-band photometry, star-formation history, own/host halo mass histories and catalogue scalars.
Optional LSST-like g/r/i cutouts rendered by `stamps.py` (morphology assigned from scaling relations tied to sSFR
and M*; the mock has no simulated morphology).

| file | what |
|---|---|
| `supermock_plugin.py` | `supermock` adapter (decodes the viewer shards; truncates histories at z_obs; RA-wedge split), `supermock` facts hook (formation lookback, host mass, infall time, colours, morphology), `supermock_lupton` image transform |
| `stamps.py` | cutout renderer (bulge + disk Sérsic, LSST PSF/pixels, real photometry); `python stamps.py` renders all of them |
| `ingest.yaml`, `pretrain.yaml`, `tasks.yaml`, `vlm.yaml` | configs (paths from `$SUPERMOCK_DATA` and `$SCIGLOT_WORK`, default `runs/`) |
| `run_all.sh` | cutouts → ingest → chained PBS jobs (Aurora): pretrain → align → SFT → GRPO |
| `build_notebook.py` → `supermock_walkthrough.ipynb` | cutout gallery, data, FM inference (scalars and whole SFH / MAH / SED curves, photo-z per redshift bin), VLM answers next to cutouts, stage comparison |

```bash
git clone https://github.com/nesar/supermock3d                      # the data (data/details.json + data/details/*.bin)
export SUPERMOCK_DATA=$PWD/supermock3d/data SCIGLOT_WORK=/path/with/space   # outputs go to $SCIGLOT_WORK/supermock/
# from the sciglot package root:
python examples/supermock/stamps.py                                  # ~305k cutouts, 7.5 GB float16 (multiprocess)
sciglot ingest --adapter supermock --config examples/supermock/ingest.yaml --plugins examples/supermock/supermock_plugin.py
sciglot pretrain  --config examples/supermock/pretrain.yaml            # or all stages as jobs:
ACCOUNT=<proj> QUEUE=<queue> SCIGLOT_ENV=<env.sh> bash examples/supermock/run_all.sh
```
The VLM uses `allenai/OLMo-1B-0724-hf` and `google/siglip2-base-patch16-224` from the Hugging Face Hub. Compute nodes
are often offline (`jobs/aurora.pbs` sets `HF_HUB_OFFLINE=1`): download both into `$HF_HOME` on a login node first,
e.g. `huggingface-cli download allenai/OLMo-1B-0724-hf`.

Results: see `RESULTS.md` (filled in from the runs' `eval*.json`).
Caveat: the mock photometry and SEDs are noiseless, so photo-z and property errors are optimistic.
