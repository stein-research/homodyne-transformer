# Vendored code

The TD-Born Transformer is built on two earlier Born-rule models by the same authors. Their code is copied here from
their public releases (MIT), so that this repository runs on its own:

| folder | from | files |
|---|---|---|
| `reading_why/` | [stein-research/reading-why](https://github.com/stein-research/reading-why) `src/core/`, `src/optics/` | `models.py` (the e-SNLI Born Transformer), `synth.py`, `esnli.py`, `data.py`, `evidence.py`, `train.py`, `compile_hw.py` |
| `writing_why/` | [stein-research/writing-why](https://github.com/stein-research/writing-why) `src/core/` | `models.py` (the Born language models), `tasks.py`, `tinywords.py`, `stories.py`, `tinystories.py`, `wikiwords.py` |

The files are unchanged except for one line in `train.py` and `compile_hw.py`, which put their own folder on the
import path. Both folders have a `models.py`, so one process uses one of them (`src/core/paths.py`): the e-SNLI
scripts use `reading_why/`, the TinyStories scripts (`td_lm.py`, `td_story.py`, `step9_euler.py`) `writing_why/`.
