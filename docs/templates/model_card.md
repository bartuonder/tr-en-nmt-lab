---
language:
  - tr
  - en
license: cc-by-sa-4.0
library_name: ctranslate2
pipeline_tag: translation
datasets:
  - wmt/wmt16
metrics:
  - bleu
  - chrf
model-index:
  - name: tr-en-nmt-student
    results:
      - task:
          type: translation
          name: Turkish to English translation
        dataset:
          type: wmt/wmt16
          name: WMT16 newstest2016
          config: tr-en
          split: test
        metrics:
          - type: bleu
            value: {{ rq4#rows[model=kd-6x2-d512-unigram_8000-d0.1-s1&engine=ct2-int8_float16].test_bleu | .2f }}
            name: BLEU
          - type: chrf
            value: {{ rq4#rows[model=kd-6x2-d512-unigram_8000-d0.1-s1&engine=ct2-int8_float16].test_chrf | .2f }}
            name: chrF++
---
<!-- Written from docs/templates/model_card.md by scripts/make_report.py. Edit the template. -->

# Turkish to English translation (small from-scratch Transformer)

Two Turkish-to-English models in CTranslate2 format (int8_float16), from a research project that
implements and trains the Transformer from scratch.

Code, report and results:
[github.com/bartuonder/tr-en-nmt-lab](https://github.com/bartuonder/tr-en-nmt-lab)

| Directory | Model | Params (M) | Size (MB) | Test BLEU | Test chrF++ |
|---|---|---|---|---|---|
| `student` | distilled, {{ rq4#rows[model=kd-6x2-d512-unigram_8000-d0.1-s1&engine=ct2-int8_float16].encoder_layers }} encoder and {{ rq4#rows[model=kd-6x2-d512-unigram_8000-d0.1-s1&engine=ct2-int8_float16].decoder_layers }} decoder layers | {{ rq4#rows[model=kd-6x2-d512-unigram_8000-d0.1-s1&engine=ct2-int8_float16].parameters | M }} | {{ rq4#rows[model=kd-6x2-d512-unigram_8000-d0.1-s1&engine=ct2-int8_float16].size_mb | .0f }} | {{ rq4#rows[model=kd-6x2-d512-unigram_8000-d0.1-s1&engine=ct2-int8_float16].test_bleu | .2f }} | {{ rq4#rows[model=kd-6x2-d512-unigram_8000-d0.1-s1&engine=ct2-int8_float16].test_chrf | .2f }} |
| `teacher` | {{ rq4#rows[model=unigram_8000-d0.3-s1&engine=ct2-int8_float16].encoder_layers }} encoder and {{ rq4#rows[model=unigram_8000-d0.3-s1&engine=ct2-int8_float16].decoder_layers }} decoder layers | {{ rq4#rows[model=unigram_8000-d0.3-s1&engine=ct2-int8_float16].parameters | M }} | {{ rq4#rows[model=unigram_8000-d0.3-s1&engine=ct2-int8_float16].size_mb | .0f }} | {{ rq4#rows[model=unigram_8000-d0.3-s1&engine=ct2-int8_float16].test_bleu | .2f }} | {{ rq4#rows[model=unigram_8000-d0.3-s1&engine=ct2-int8_float16].test_chrf | .2f }} |

Scores are sacreBLEU (BLEU with 13a tokenization, chrF++ with word order two) on newstest2016,
computed with these CTranslate2 files on a GPU, beam search with the settings in `bundle.json`.

## How to load

Requires `ctranslate2`, `sentencepiece` and `huggingface_hub`.

```python
import json
from pathlib import Path

import ctranslate2
import sentencepiece
from huggingface_hub import snapshot_download

bundle = Path(snapshot_download("OWNER/REPOSITORY")) / "student"
info = json.loads((bundle / "bundle.json").read_text(encoding="utf-8"))
tokenizer = sentencepiece.SentencePieceProcessor(model_file=str(bundle / "tokenizer.model"))
translator = ctranslate2.Translator(str(bundle), device="auto")

sentences = ["Merhaba dünya."]
source = [pieces + ["</s>"] for pieces in tokenizer.encode(sentences, out_type=str)]
results = translator.translate_batch(
    source,
    beam_size=info["beam_size"],
    length_penalty=info["length_penalty"],
    patience=info["patience"],
    max_decoding_length=info["max_length"],
    min_decoding_length=0,
    suppress_sequences=[["<pad>"], ["<s>"]],
)
translations = tokenizer.decode([result.hypotheses[0] for result in results])
print(translations)
```

On a CPU, CTranslate2 computes in a supported type close to int8_float16.

## Intended use

Research and demonstration: studying tokenizers, distillation, quantization and serving on a
small translation task. Not for use where translation errors matter.

## Training data

WMT16 Turkish-English training data (the SETimes news corpus), {{ data#splits.train.after.pairs | , }}
sentence pairs after cleaning. The student was trained on the teacher's translations of the same
sources. The corpus compiler publishes the corpus as CC-BY-SA; no terms were found for the
original articles.

## Limitations

- Quality is low compared with systems pretrained on large data; fluent but wrong output occurs.
- Trained on news from one source; other domains are likely to be much worse.
- One direction only. Input beyond the model's maximum length is not supported.
- With int8_float16 weights the translation of a sentence can depend on the other sentences of
  its batch.
- CTranslate2 and the original PyTorch decoder stop beam search differently, so their outputs
  differ for some sentences although both compute the same probabilities.
- Reported from one training seed per model.

## License

The model files in this repository (weights, vocabularies, tokenizers and settings) are released
under the [Creative Commons Attribution-ShareAlike 4.0 International
license](https://creativecommons.org/licenses/by-sa/4.0/), following the share-alike license that
the compiler of the training corpus, Nikola Ljubešić, states for it (the compiler's page linked
version 3.0 when last read). No terms were found for the original articles, and this license
cannot grant rights that the data does not. The code that produced the models is under the MIT
license.
