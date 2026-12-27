# Data

Neither dataset is stored here; each is downloaded into this folder and checked by its SHA-256.

## e-SNLI -> `data/esnli/`

e-SNLI (Camburu et al., NeurIPS 2018; https://github.com/OanaMariaCamburu/e-SNLI, MIT licence, see
[`LICENSE-e-SNLI`](LICENSE-e-SNLI)) extends SNLI (Bowman et al., EMNLP 2015; sentences under CC BY-SA 4.0). The four
CSV files at commit `7b585a3f` are downloaded by `vendor/reading_why/esnli.py` (`fetch()`) the first time a script or
notebook needs them and checked against [`SHA256SUMS`](SHA256SUMS); the demo fetches only the test split (7 MB), the
training notebook all four (about 200 MB). [`../results/esnli_vocab.json`](../results/esnli_vocab.json) is the
models' vocabulary (22,319 entries, from the training split); as a list of words from the SNLI sentences it is shared
under CC BY-SA 4.0.

## TinyStories V2 (GPT-4 splits) -> `data/tinystories/`

From https://huggingface.co/datasets/roneneldan/TinyStories (`resolve/main/<file>`); override the location with
`WRITING_WHY_TINYSTORIES=/path/to/TinyStoriesV2-GPT4-valid.txt` (the training file is read from the same folder).
Needed to train or test the TinyStories models, not to let them write.

| file | bytes | sha256 |
|---|---|---|
| `TinyStoriesV2-GPT4-valid.txt` | 22,502,601 | `6874bae9a4c1a4e7edcf0e53b86c17817e9cf881fc75ff2368da457b80c0585d` |
| `TinyStoriesV2-GPT4-train.txt` | 2,227,753,162 | `6418d412de72888f52b5142c761ac21a582f7d1166f0bfbdb5f03ccfdec90443` |

Licence: CDLA-Sharing-1.0 (the dataset card). Reference: R. Eldan and Y. Li, arXiv:2305.07759 (2023). The word
vocabulary built from its training stories is [`../results/vocab_tinystories.json`](../results/vocab_tinystories.json)
(derived data, CDLA-Sharing-1.0), so the models write without the 2.2 GB training file.
