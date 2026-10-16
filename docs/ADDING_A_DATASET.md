# Adding a dataset

Three YAML files and (optionally) one Python plugin.

## 1. Schema — what the data is

```yaml
name: my_survey
object: star                       # noun for questions ("this star")
facts_hook: my_survey              # optional: Python hook for derived facts
plugins: [/path/to/my_plugin.py]   # optional: modules to import (registrations)
modalities:
  spectrum: {type: sequence, length: 4000, patch: 40, norm: zscore}
  lc:       {type: sequence, length: 500, patch: 10}                    # light curve; NaN = gap
  params:   {type: scalars, names: [teff, logg, feh, mass]}
  flags:    {type: categorical, names: [binary], classes: [2], role: target}   # never shown: must be inferred
  neighbours: {type: set, max_items: 32, features: [dra, ddec, mag], ordered: false, anchor_features: [dra, ddec]}
  image:    {type: image, shape: [1, 32, 32], patch: 4, norm: asinh, dtype: float16, role: input}
  sky:      {type: scalars, names: [ra, dec], role: aux}                # stored for facts/splits only
presets:
  photometric: {lc: all, image: all}
  spectroscopic: {spectrum: all}
  spec_with_teff: {spectrum: all, params: [teff]}   # a feature subset of a modality
```

Choosing types
* fixed grid 1-D signal → `sequence` (patch = values per token; aim for 10–60 tokens per modality)
* named numbers → `scalars`; integer labels → `categorical`
* variable-length unordered collections → `set` (`ordered: false` + `anchor_features` so a masked item stays
  identifiable; `ordered: true` if items are sorted, e.g. by pT)
* arrays → `image` (patch must divide H and W); large images: `dtype: float16`
* anything else → write a tokenizer (README → Extending)

Roles: `both` (default), `input` (never a reconstruction target, e.g. raw images), `target` (labels to infer),
`aux` (not in the model: ids, sky positions, nuisance metadata for facts).

## 2. Ingest — raw files → ArrayStore

No code (`files` adapter):

```yaml
adapter: files
schema: schema.yaml
out: /scratch/my_survey_store
sources:
  spectrum: {path: spectra.h5, key: flux}
  lc: {path: lc.npy}
  params: {path: catalog.parquet, columns: [teff, logg, feh, mass]}
  flags: {path: catalog.parquet, columns: [is_binary], dtype: int32}
  neighbours: {path: neighbours.npz, key: arr}
  image: {path: cutouts.npy}
  sky: {path: catalog.parquet, columns: [ra, dec]}
split: {kind: group, column: {path: catalog.parquet, columns: [healpix8]}, fractions: [0.8, 0.1, 0.1]}
```

Always split by something physically independent (sky region, run, simulation box, observing night) when
neighbouring records are correlated — random splits overstate skill.

Custom ingestion (decoding a bespoke format, truncating histories, rendering images): register an adapter, see
`examples/supermock/supermock_plugin.py`.

## 3. Tasks — what to ask

```yaml
object: star
derive:
  evol: {from: logg, bins: [3.5], labels: [giant, dwarf]}
  ratio: {expr: "mass / 1.0"}
tasks:
  - name: teff
    questions: ["What is the effective temperature of this {object}?"]
    answer: "Its effective temperature is {teff:.0f} K."
    metrics: {teff: [mae, rel]}
    rewards: {teff: {scale: 100}}           # GRPO accuracy reward exp(-|err|/scale); kind: rel_1pz for (1+z)-relative
  - name: stage
    answer: "It is a {evol} star with log g = {logg:.2f}."
  - name: binarity
    answer:
      - {when: "binary == 1", text: "It is a binary {object}."}
      - {text: "It is a single {object}."}
caption: [teff, stage, binarity]
```

The answer template *is* the output format: numeric fields are parsed with their precision, categorical fields
against their known labels, variants by which one matched. Keep each answer one sentence ending in a full stop.

## 4. Runs

* `pretrain.yaml` — model size, masking presets (the conditions you will ask the model about at inference),
  eval targets.
* `vlm.yaml` — lanes, LLM, regimes (what each sample shows and which tasks are asked), train/eval.

Start small (`train.steps=200`) on one device, check `eval_*.json`, then scale out with `jobs/`.
