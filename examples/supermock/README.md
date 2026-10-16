# SuperMock v3 galaxies (simulated lightcone)

Data: the supermock3d viewer subsample (github.com/nesar/supermock3d, `data/`): 305,330 SPHEREx-bright galaxies with
SED (500), 118-band photometry, star-formation history, own/host halo mass histories and catalogue scalars.
Optional LSST-like g/r/i cutouts rendered by `stamps.py` (morphology assigned from scaling relations tied to sSFR
and M*; the mock has no simulated morphology).

| file | what |
|---|---|
| `supermock_plugin.py` | `supermock` adapter (decodes the viewer shards; truncates histories at z_obs; RA-wedge split), `supermock` facts hook (formation lookback, host mass, infall time, colours, morphology), `supermock_lupton` image transform |
| `stamps.py` | cutout renderer (bulge + disk Sérsic, LSST PSF/pixels, real photometry) |
| `ingest.yaml`, `pretrain.yaml`, `tasks.yaml`, `vlm.yaml` | configs |
| `run_all.sh` | chained PBS jobs on Aurora: pretrain → align → SFT → GRPO |

```bash
scifm ingest --adapter supermock --config examples/supermock/ingest.yaml --plugins examples/supermock/supermock_plugin.py
ACCOUNT=<proj> QUEUE=<queue> SCIFM_ENV=<env.sh> bash examples/supermock/run_all.sh
```

Results: see `RESULTS.md` (filled in from the runs' `eval*.json`).
Caveat: the mock photometry and SEDs are noiseless, so photo-z and property errors are optimistic.
