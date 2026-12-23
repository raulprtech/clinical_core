# CC-AL-19 · Research checks only

Use Python 3.11 or newer. Workflow-independent prototype. No automatic approval, dataset installation, training or changes to deployment. The static code analyzer only parses a bounded slice and never executes it. Shared symbols are not proof of row overlap. A role assigned by train_test_split is relative to that operation. Dynamic calls, mask semantics, hidden helper bodies, conditional paths, library internals and full interprocedural tracing remain unresolved. Only use the cards for triage.

The checks module normalizes selected bilingual field names. It links explicit identifiers, not raw lesion numbers, and evaluates a single landmark per person. Use globally unique tokens within each namespace. Use one row per expected modality with the latest availability of any of its inputs, a cutoff, observation end, cohort entry, horizon end and exit (event or censoring). A participant must be under observation at the cutoff. The definition here excludes events at the landmark. Availability equal to the cutoff is allowed. An absent date or zone requires review. The checks require truthful declarations and cannot discover silent omissions.

For local reproduction run

```sh
python -m unittest discover -s tests -p test_cc_al19.py
python code/tools/cc_al19_replay.py /path/to/local/csvs
```

Use pad.csv and isic.csv from split entries 23 and 41 in cc_al15_sources.json, plus history0.csv and history1.csv from the two splits.csv paths specified in cc_al19_history.json. Compare hashes with cc_al19_results.json. Keep all individual rows out of git. Historical tests repeat per seed. Synthetic perturbations duplicate a single linked asset across training and heldout, once per identifier namespace and seed. They test instrumentation only. No inference about prevalence follows. No crossing for PAD is scoped to explicit patient/image IDs. The raw lesion namespace still needs clarification.
