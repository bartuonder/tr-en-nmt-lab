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

These notes record what the distributors state, as read on 2026-12-01 unless noted. They are not
legal advice.

| Material | Statement found | Reading |
|---|---|---|
| SETIMES parallel corpus (OPUS package `v2`) | The README inside the downloaded package says the corpus was compiled by Nikola Ljubešić from setimes.com articles and is "provided under the CC-BY-SA license". The package's LICENSE file says it "comes with the same license as the original sources". The compiler's page, which linked version 3.0 when first read (2026-11-29), no longer answered. | CC-BY-SA as stated by the compiler |
| Original SETimes.com articles | No terms of use of the original site were found. | no statement found |
| newsdev2016 and newstest2016 | `dev.tgz` and `test.tgz` contain no license file, and the WMT16 task page states neither a license nor a permitted use. The WMT17 task page allows research use of the data released for WMT17; it does not speak about these sets. | no statement found |
| Hugging Face packaging `wmt/wmt16` | Dataset card declares `license: unknown`. | unknown |
| `Helsinki-NLP/opus-mt-tr-en` (reference only) | Model card declares `apache-2.0`. | as declared |
| `facebook/nllb-200-distilled-600M` (reference only) | Model card declares `cc-by-nc-4.0` (non-commercial). | as declared |
| `Unbabel/wmt22-comet-da` (metric only) | Model card and LICENSE file declare Apache-2.0. | as declared |
| `FacebookAI/xlm-roberta-large` (configuration and tokenizer, for the metric) | Model card declares `mit`. | as declared |

The metric files are downloaded by `metrics/score_comet.py` at fixed revisions and verified:
`Unbabel/wmt22-comet-da` at `2760a223ac957f30acfb18c8aa649b01cf1d75f2`, checkpoint SHA-256
`e213091cde220f97b89f8bdfa750c458cfea741ad62affb455b59900210ff2af`; `FacebookAI/xlm-roberta-large`
at `c23d21b0620b635a76227c604d44e43a9f0ee389`.

Check the terms yourself before redistributing data or models trained on it.

## Checksums

Written by `scripts/prepare_data.py` from the files it used and produced.

<!-- checksums:begin -->
| File | SHA-256 |
|---|---|
| `train-00000-of-00001.parquet` (source) | `0195fe43ea5ed06b7d243112459a021f33780351543d853b0d6420ab19759def` |
| `validation-00000-of-00001.parquet` (source) | `76f7f6c9b43d09ee013ee9494009d0cd1835d773a258bc847c22f3d3ee29fa31` |
| `test-00000-of-00001.parquet` (source) | `5c2226d153ed115b81901eb32396a2b8b2c1b5f6f99035e4b1fb9e4a28c81f9f` |
| `dev.tgz` (source) | `f921715925628a29d624f510ca484fc259021c0ae942808af55d76e33fad47e2` |
| `test.tgz` (source) | `fd10618635ec3d08f4dbdeebc9ea11d623969daff1f712a45351a934d035036a` |
| `en-tr.txt.zip` (source) | `b6529d83083b309cb0cca766a0e21eb40eab3745b5b8596dca2d0f0cf8c76bff` |
| `train.tr` (prepared) | `1e1509abbec5742639fb58568cff56acff05be0193c13dd7f572ed8a0d8c8f1d` |
| `train.en` (prepared) | `f2d2ca74633f768976270f42e65a47a66ed702768179a377dc4081c30c9f7ede` |
| `valid.tr` (prepared) | `aaeaf685b3e512b5cfadf44d17581fe7e9b5d234e585c5c17113cd4c59a3f618` |
| `valid.en` (prepared) | `73b3f92f63b01a0cf8a576fc673293cea6ff68a85787175c972ca93a68b486cf` |
| `test.tr` (prepared) | `9f3fd0b40b3ddcce1d894779ce25a9886092b3c08e47f1572a45000b9c4027c6` |
| `test.en` (prepared) | `d3d06b4fdd885998f8e9fc657a980cee61ad282b223edde0601f9339bbef41ab` |
<!-- checksums:end -->
