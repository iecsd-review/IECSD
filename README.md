# IECSD and ECO-CartNet

IECSD (Indian Editorial Cartoon Sentiment Dataset) is a sentiment dataset of Indian editorial cartoons. Each cartoon is
labelled **Positive**, **Negative** or **Neutral** by the attitude the cartoonist expresses toward the topic (the stance
towards a target, not the emotion felt by the reader), following a written rulebook, and annotated for irony and its type.
This repository holds the annotations, sample cartoons and the model code of ECO-CartNet (Ecology–Chemistry–Optics Cartoon
Network) from the paper *"ECO-CartNet: A Physics-Inspired Model for Sentiment Analysis of Indian Editorial Cartoons with
Benchmarking of Multimodal Large and Reasoning Language Models"* (under review).

> **For review only.** Until the paper is published, the contents may be viewed for peer review and must not be
> copied, redistributed or used to train models (see [LICENSE](LICENSE)). The full release follows publication.

## At a glance

| | |
|---|---|
| Cartoons | 412 single-panel editorial cartoons |
| Labels | 171 Negative (41.5%), 123 Positive (29.9%), 118 Neutral (28.6%) |
| Cartoonists | 43 |
| Sources | The Times of India, the cartoonists' accounts on X, The Indian Express and around 25 other outlets |
| Dates | 380 of the 385 dated cartoons from 2018 to September 2026 |
| Irony | 102 ironic cartoons (84 Negative, 17 Neutral, 1 Positive); 37 verbal, 12 situational, 5 visual recorded |
| Text in the cartoon | transcribed for 341 cartoons (82.8%); English, with Hindi in 21 and Kannada in 2 |
| Agreement | two blind re-annotations of a random 114-cartoon sample (28%): 66.7% and 71.1% agreement with the labels (Cohen's κ = 0.50 and 0.57), 76.3% with each other (κ = 0.64) |

## Contents

| Path | What it is |
|---|---|
| `data/IECSD_v1.2_annotations.csv` | one row per cartoon (UTF-8), columns below |
| `data/IECSD_v1.2_stats.json` | counts computed from the CSV |
| `data/reannotation/first_author.csv`, `second_annotator.csv` | the two blind re-annotations (`image_id`, `label`) |
| `data/rulebook.*` | the labelling rulebook |
| `samples/` | six sample cartoons (two per class), reduced and watermarked, with `credits.csv` |
| `code/eco_cartnet.py` | the ECO-CartNet model: TMAM, WICE, LVSD |

### Columns of `IECSD_v1.2_annotations.csv`

| Column | Meaning |
|---|---|
| `image_id`, `file_name` | identifier of the cartoon and the file name used in the paper |
| `label` | human sentiment label: Positive, Negative or Neutral |
| `irony`, `irony_type` | whether the cartoon is ironic, and the type where it was recorded (verbal, situational, visual) |
| `cartoonist`, `cartoonist_as_credited` | one name per cartoonist, and the credit as found |
| `newspaper`, `newspaper_as_credited` | one name per outlet ("Independent" = the cartoonist's own page or social media), and the original |
| `publication_date` | YYYY-MM-DD where known |
| `text_in_image` | human transcription of the text printed in the cartoon |
| `text_model_input` | the same text with cartoonist and outlet names removed: the only text the models read |
| `language_text_in_image` | language(s) of the printed text |

The labels are human only; no AI suggestion was used as a label or a model input. Annotator notes and the captions that
accompanied the cartoons are not included, because they can reveal the label.

## Images and copyright

The cartoons are copyrighted by their cartoonists and publishers, so **the images are not distributed**. The six samples
are reduced, watermarked copies shown for review, each credited to its cartoonist and outlet. Each cartoon can be found
from its cartoonist, outlet and publication date.

## Model

`code/eco_cartnet.py` needs only PyTorch (≥ 2.0). It takes frozen features: image tokens (CLIP ViT-L/14, 16×16 patches),
text tokens of the printed text (RoBERTa-base) and a global CLIP embedding.

```python
from eco_cartnet import ECOCartNet
net = ECOCartNet()                                   # 1.59M trainable parameters
logits, readouts = net(P, T, m, ht, Vm, G, ds)       # inputs are described at the top of the file
readouts["A"], readouts["R"], readouts["x"]          # TMAM attention, WICE reflectance, LVSD class populations
```

`python code/eco_cartnet.py` runs a check with random inputs. The ablation variants of the paper are
`ECOCartNet(tmam="mean")`, `ECOCartNet(wice="none")`, `ECOCartNet(wice="fresnel_unbounded")`,
`ECOCartNet(lvsd="lv")`, `ECOCartNet(lvsd="linear")` and `ECOCartNet(use_global=False)`.

## Citation

To be added after publication.
