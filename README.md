# Arabic Handwritten Letter and Word Reader

Recognises the 28 handwritten Arabic letters with a MobileNetV2 fine-tuned from ImageNet, then reads words written as separate letters: binarise, connected components, attach dots to their letters, classify right to left, and check against a dictionary.

![demo](demo.gif)

## Result

Letters: CNN 93.8% against 90.0% for HOG + kNN on 3,360 test letters · words: 79.2% raw, 96.5% with a dictionary

## How to run

Needs Python 3.12 or newer.

```bash
git clone https://github.com/WorthySkill/arabic-letter-ocr
cd arabic-letter-ocr
pip install -r requirements.txt
python fetch_data.py
python main.py read my_line.jpg
python main.py train
```

## Files

| File | Purpose |
|---|---|
| `segment.py` | binarise, components, dot attachment |
| `model.py` | HOG baseline and CNN |
| `main.py` | training, word reader, demo |
| `utils.py` | image, GIF and results helpers |
| `results.json` | every number quoted above, written by the code |

## Data

[AHCD](https://github.com/mloey/Arabic-Handwritten-Characters-Dataset) (El-Sawy et al. 2017), 16,800 letters. Test words are composed from test-set letters only. Each dataset belongs to its authors; check their terms before reusing it.

## Limits

- Reads separated letters. Joined cursive writing needs a sequence model.
- The dictionary has about 50 words; a bigger one will correct less.
- Most common mistake: ن read as ت (11 of 120).

<!-- reflection -->

## What I learned

Many letters share the same body and differ only in their dots, so losing or misplacing a dot changes the answer. A small dictionary fixed most word errors, even though the letter model stayed the same.
<!-- /reflection -->

## Built with

Python · PyTorch · timm · OpenCV. CSE381 Computer Vision, MSA University.
