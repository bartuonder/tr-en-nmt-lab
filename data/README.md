# Data: WMT16 Turkish-English

Nothing in this directory except this file is tracked. No data is redistributed by this
repository.

## Reproduce

From the repository root:

```bash
uv run python scripts/prepare_data.py --config configs/data.yaml
```

The script downloads about 90 MB into `data/raw/wmt16_tr_en/`, verifies the sources, and writes
aligned one-sentence-per-line files `{train,valid,test}.{tr,en}` into `data/wmt16_tr_en/`.
Counts, filter statistics and checksums are saved to `results/data_stats.json`.

## Sources

| Split | Content | Loaded from | Checked against |
|---|---|---|---|
| train | SETIMES2 (SETimes news portal) | `wmt/wmt16` on Hugging Face, config `tr-en` | OPUS SETIMES v2 `en-tr`, Moses format |
| valid | newsdev2016, Turkish to English | same | official WMT16 `dev.tgz` |
| test | newstest2016, Turkish to English | same | official WMT16 `test.tgz` |

- Hugging Face dataset: <https://huggingface.co/datasets/wmt/wmt16> at revision
  `41d8a4013aa1489f28fea60ec0932af246086482`.
- WMT16 shared task: <https://www.statmt.org/wmt16/translation-task.html>
- OPUS: <https://opus.nlpl.eu/> (J. Tiedemann, 2012, *Parallel Data, Tools and Interfaces in
  OPUS*, LREC).

Every run requires that the validation and test lines are identical to the segments of the
official SGM files, and that the set of training pairs equals the set of unique pairs in the
OPUS package.

## Preparation

- Validation and test are written unchanged.
- Training pairs are stripped, then dropped if a side is empty, if the exact pair already
  occurred, if the Turkish/English word ratio is outside the configured bounds, or if a side is
  longer than the configured maximum. Thresholds are in `configs/data.yaml`.
- No character normalization or character-level filtering is applied. The English side of the
  training data contains a few replacement and control characters left over from the original
  encoding.

## License notes

These notes record what the distributors state. They are not legal advice.

| Material | Statement found | Status |
|---|---|---|
| SETIMES parallel corpus | The corpus compiler's page (<http://nlp.ffzg.hr/resources/corpora/setimes/>) and OPUS state CC-BY-SA; the compiler links version 3.0. The OPUS package says it "comes with the same license as the original sources". | CC-BY-SA as stated by the compiler |
| Original SETimes.com articles | Terms of the original site were not examined. | to be verified |
| newsdev2016 and newstest2016 | No license file for these sets in `dev.tgz` or `test.tgz`, and no license statement for them found on the task page. | to be verified |
| Hugging Face packaging `wmt/wmt16` | Dataset card declares `license: unknown`. | unknown |

## Checksums

Written by `scripts/prepare_data.py` from the files it used and produced.

<!-- checksums:begin -->
<!-- checksums:end -->
