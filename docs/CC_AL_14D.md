# CC-AL-14D · KIRC audit

Run locally from the root. No fitting is needed to verify historical outputs.

```sh
python -m unittest discover -s tests -p test_cc_al14.py
python code/tools/cc_al14.py results_vision/stunet_vs_resnet18_2p5d_preliminary_50 vision
python code/tools/cc_al14.py results_fusion/trimodal_risk_fusion_resnet_diagnostic_210 fusion
```

The historical CLI expects seeds 42, 123, 456, 789 and 1024. Both calls intentionally return 2 (review) without external evidence. Exit 0 means only that the declared checks pass. Exit 3 blocks a detected violation. Other errors invalidate the run. Never commit local manifests.

The two evaluation scripts check one row per participant, disjoint partitions and output alignment. The fusion script also checks inner-fold coverage. Pass --audit-manifest PATH to either evaluator to require complete identity and timing evidence before fitting. Omitting the option leaves timing and alias coverage unverified. It is also available as --manifest PATH on the historical CLI.

A fictional single-person vision manifest looks like this.

```json
{"identity_complete":true,"features_complete":true,"links":[["P1","scan-1"]],"times":[
 {"case_id":"P1","modality":"vision","available_at":"2026-01-01T08:00:00Z","prediction_at":"2026-01-01T09:00:00Z"}
]}
```

Supply one row per person and modality (vision, plus text and tabular for fusion). Use the latest availability of any input in the modality, across both encoders for the vision comparison. Supply a consistent prediction cutoff per person and timezone-aware timestamps. Same-time availability is allowed. Use globally unique, namespaced aliases and connect only identity-equivalent entities or identical source assets. TCGA suffixes collapse to participants. The two completeness flags are attestations by the producer. Silent omissions, incorrect timestamps, upstream fitting provenance and unreported patient relationships cannot be certified here.

Historical replay at 78e9f3f1 reproduced 1,300 assignments, 260 predictions and 35 concordance values. No raw availability timestamps were recovered for the 680 expected person-modality records. These are missing evidence, not 680 confirmed violations. See cc_al14_results.json for counts. Synthetic controls injected into copies are separate from historical observations.
