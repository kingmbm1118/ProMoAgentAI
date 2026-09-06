# results/

Generated BPMN, one file per input description in `raw/`.

```
results/
├── telecom/{simple,moderate,advanced}/   output for raw/telecom/
└── pet/                                  output for raw/pet/
```

`pet/` holds the generated model for each of the 45 PET descriptions. `telecom/`
holds a 50-model sample of the output from the industrial runs, so the two corpora
stay separated.

Filenames mirror the input: `raw/pet/doc-1.1.txt` produces `results/pet/doc-1.1.bpmn`.
