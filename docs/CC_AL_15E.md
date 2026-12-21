# CC-AL-15E · Independent checks of public split files

Retrieve the two CSV files from the pinned split URLs in cc_al15_sources.json. Keep files outside the repository and verify the SHA-256 values in the aggregate JSON reports. No healthcare records are needed in the repository. From the project root use

```sh
python -m unittest discover -s tests -p test_cc_al15.py
python code/tools/cc_al15.py /path/to/pad_split.csv img_id
python code/tools/cc_al15.py /path/to/isic_clinical_v1.csv isic_id
```

The check covers train, val and test. Excluded images are counted separately. Overlaps count distinct key values occurring in multiple active partitions. They are never counts of people unless the key is a reliable patient identifier. IDs are case-sensitive after trimming. The CLI prints a diagnostic, not an authorization.

PAD-UFES-20 had no observed patient ID or image ID overlap among 2,298 rows. A raw lesion ID check flagged 125 keys across splits. The patient plus lesion pair had no overlap. 250 raw lesion keys occurred with multiple patient IDs. Confirm the intended namespace before interpreting these flags.

ISIC had 7,983 active rows after excluding 1,333. Known patient IDs did not recur across partitions. 5,169 active images lack a patient ID and 52 lack both patient and lesion IDs. This limits ascertainment. Missing IDs do not establish leakage. Both reports remain under review.

This audit is independent of the bilingual decision experiment. No findings from the CSV checks were passed to the graph as complete identity evidence. See the linked Clinical-Nigma research branch for the policy replay.
