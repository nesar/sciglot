# sciglot — multimodal scientific foundation models and science-language models

`sciglot` turns any dataset of per-object multimodal records — simulations, observations, collider events, lab
measurements — into

1. **a foundation model**: a masked multimodal transformer pre-trained to reconstruct any modality from any other
   (e.g. physical properties from observables), and
2. **a science-language model**: the frozen foundation model (plus, optionally, a pretrained vision tower) bridged into
   any Hugging Face causal LM, trained to answer questions about records (**align → SFT → GRPO**), and scored by
   parsing its answers against ground truth.

Everything is configured with YAML: a **schema** (what the data is), **tasks** (what to ask, how answers look), and
run configs. No dataset-specific code is needed unless you want custom ingestion or derived facts, which plug in
through small registries. Standalone — it depends only on `torch`, `numpy`, `pyyaml` (and `transformers` for the
language-model part).

```
 raw data ──adapter──► ArrayStore ──► FoundationModel (masked multimodal pre-training)
                          │                    │ frozen tokens
                          │                    ▼
      tasks.yaml ──► TaskSet ──► QA data ──► VLM: [lane tokens] + prompt ──► LLM ──► answer ──► parse ──► metrics / rewards
                                   ▲             ▲
                       vision tower (optional) ──┘
```

## Concepts

| concept | where | what |
|---|---|---|
| **Schema** | `sciglot/schema.py` | modalities with a *type*, *role*, normalisation; named **presets** = "what is shown" conditions |
| **Modality types** | `sciglot/model/tokenizers.py` | `sequence` (spectra, light curves, waveforms, histories), `scalars`, `categorical`, `set` (particles, hits, stars — ordered or permutation-invariant with anchor features), `image` |
| **Roles** | schema | `both` (input + reconstruction target), `input`, `target` (never shown: labels/truth to infer), `aux` (facts only) |
| **ArrayStore** | `sciglot/data/store.py` | chunked, memory-mapped per-modality arrays + split + train-split normalisation stats; scales to 10⁸+ rows |
| **Adapters** | `sciglot/data/adapters` | `files` (npy/npz/HDF5/Parquet/CSV, no code) or your own registered adapter; split by random / column / **group hash** (sky patch, run, simulation box) |
| **FoundationModel** | `sciglot/model/fm.py` | one token sequence over all modalities; masking curriculum = presets + modality dropout + token masking |
| **TaskSet** | `sciglot/text/tasks.py` | Q/A templates with typed fields (`{z:.3f}` numeric, `{state}` categorical), derived facts (bins, expressions), conditional answer variants; parsers are generated from the templates |
| **VLM** | `sciglot/vlm/model.py` | lanes (`fm`, `vision`, `embedding`: tokens precomputed by an external encoder) → projectors (`mlp` or `resampler`) → any HF causal LM; LoRA built in |
| **Training** | `sciglot/train/pretrain.py`, `sciglot/vlm/{train,grpo}.py` | DDP on torchrun / mpiexec (Aurora PALS, MPICH, OpenMPI) / SLURM; XPU, CUDA, MPS, CPU |

## Install

```bash
# torch first (site build on HPC: Aurora frameworks module, Polaris conda, NERSC pytorch module, ...)
pip install --no-deps -e .            # never let pip replace the accelerator torch
pip install pyyaml numpy transformers safetensors pillow   # if not already present (Gemma 4 needs transformers >= 5)
pytest -q                             # CPU tests: every modality type, store, FM, tasks, VLM align/SFT/GRPO
```

## Quick start (your own data, no code)

```bash
sciglot ingest --adapter files --config ingest.yaml     # -> ArrayStore (schema inline or schema.yaml)
sciglot inspect /path/to/store
sciglot pretrain  --config pretrain.yaml                # or: mpiexec -n 12 ... (jobs/aurora.pbs, jobs/slurm.sbatch)
sciglot eval-fm   --ckpt run/ckpt_best.pt --store /path/to/store --preset observation --targets targets.yaml
sciglot train-vlm --config vlm.yaml                                   # stage 1: projectors
sciglot train-vlm --config vlm.yaml train.stage=sft train.init_from=align/final out=sft      # stage 2: + LoRA
sciglot grpo      --config vlm.yaml train.init_from=sft/final out=grpo                       # stage 3: RL, verifiable rewards
sciglot eval-vlm  --config vlm.yaml --ckpt grpo/final --regime obs
sciglot ask       --config vlm.yaml --ckpt grpo/final --row 123 --question "What is the redshift of this galaxy?"
```

Any config key can be overridden on the command line with dotted paths (`train.steps=100 lanes.0.projector=resampler`).
Config strings expand environment variables, `${VAR}` (required) or `${VAR:-default}`, so committed configs carry no
site paths (the examples write under `${SCIGLOT_WORK:-runs}`; quote such values inside `[...]` / `{...}`).

## Examples

| example | domain | shows |
|---|---|---|
| `examples/quickstart/` | toy damped oscillators (generated in the notebook) | the whole FM workflow in one notebook on a laptop CPU (~2 min): schema → store → pre-train → predictions, inpainting, embeddings, task templates and rewards |
| `examples/supermock/` | simulated galaxy lightcone (SuperMock v3) | custom adapter + facts hook; spectra, photometry, histories, scalars, rendered g/r/i cutouts; FM + VLM with an `fm` lane and a SigLIP2 `vision` lane |
| `examples/hep_jets/` | collider jet tagging (synthetic) | particle `set` modality, truth labels with `role: target`, `group` split by event, `files` adapter (no code), resampler projector |
| `examples/lightcurves/` | astronomical time series (synthetic) | multiple `sequence` modalities with gaps, class + period tasks, `derive: bins` |
| `examples/colliderml_calo/` | ColliderML calorimeter events (CERN Release 1, ttbar and ggF) | an external foundation model (the ssl_hep_np Transformer, pretrained with Point-MAE on Aurora) as the encoder: its tokens go in through an `embedding` lane; align → SFT → GRPO; deployment on raw hits |

### Language models
OLMo-1B is the default LM; Gemma 4 (E2B to 31B, base and `-it`) works too, with transformers ≥ 5. How they compare
on the examples, on held-out questions and in a text-only probe: [docs/LM_BACKBONES.md](docs/LM_BACKBONES.md).

### Notebooks
Each example has a walkthrough notebook with figures, committed with its outputs so it can be read on GitHub
without running anything. Rebuild with `python examples/<name>/build_notebook.py`, then execute it with Jupyter
(the quickstart needs nothing else; the others need the example's runs):

| notebook | figures |
|---|---|
| `examples/quickstart/quickstart.ipynb` | toy signals, loss curves, predicted vs true parameters, confusion matrix, gap inpainting, embedding PCA |
| `examples/hep_jets/hep_jets_walkthrough.ipynb` | mean jet images per class, substructure, tagging / mass / pileup from constituents, masked-particle reconstruction, embeddings, VLM answers next to each jet, stage comparison |
| `examples/lightcurves/lightcurves_walkthrough.ipynb` | light curves per class (raw + folded), class / period / amplitude, gap inpainting in both bands, embeddings, VLM answers next to each light curve |
| `examples/supermock/supermock_walkthrough.ipynb` | g/r/i cutout gallery, SED / photometry / SFH, FM scatter plots, reconstructed SFH, MAH and SED curves, photo-z per redshift bin, VLM answers next to each cutout, stage comparison |
| `examples/colliderml_calo/colliderml_calo_training.ipynb`, `colliderml_calo_deployment.ipynb` | backbone loss curve and linear probes, the 64 region tokens of an event, align / SFT / GRPO curves, per-stage evaluation, answers parsed into numbers; deployment: questions on raw test events, accuracy and time per event |

## Extending

* **New dataset** — write a schema + tasks; use the `files` adapter, or register an adapter
  (`@ADAPTERS.register("name")`, see `examples/supermock/supermock_plugin.py`). Details: `docs/ADDING_A_DATASET.md`.
* **New modality type** (graphs, point clouds with edges, spectral cubes, ...) — subclass `Tokenizer`
  (`patchify / unpatchify / embed / head / loss`) and `@MODALITY_TYPES.register("graph")`.
* **Derived facts** — `@FACT_HOOKS.register(name)` and `facts_hook: name` in the schema.
* **Rewards** — `@REWARDS.register(name)` (e.g. interval scores, physical-consistency checks) and weight them in `grpo.rewards`.
* **Metrics** — `@METRICS.register(name)`.
* **Vision preprocessing** — `@IMAGE_TRANSFORMS.register(name)` maps raw image arrays to RGB for pretrained towers.
* Plugins load via `plugins:` lists in schemas/configs, `--plugins` on the CLI, or the `sciglot.plugins` entry-point group.

## Relation to PRISM
sciglot re-implements, standalone and dataset-agnostic, the pieces of the AI-ModCon PRISM workflow used in the
GM-hackathon SuperMock project (mid-fusion encoder → projector → LLM; projector alignment → SFT → GRPO), plus the
foundation-model pre-training PRISM does not provide. It does not import PRISM.

Slides on how the fusion works: `docs/index.html` (served by GitHub Pages from `docs/`). See `docs/DESIGN.md` for the design notes and known limitations, `docs/HPC.md` for job templates.
