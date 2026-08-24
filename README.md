# Persian Food-Review Sentiment Classifier

A compact natural-language processing experiment that classifies Persian food-delivery reviews with a reproducible scikit-learn pipeline.

## Approach

1. Load the review text from the `comment` column and labels from `label`.
2. Split the data into train and test sets with a fixed random seed.
3. Convert text to TF–IDF features with unigram and bigram support.
4. Train a logistic-regression classifier.
5. Print accuracy, per-class precision/recall/F1 and a confusion matrix.

The implementation is intentionally small so that the preprocessing and evaluation path are easy to inspect.

## Repository contents

```text
main.py           Training and evaluation pipeline
utlis.py          Supporting utilities
requirements.txt  Python dependencies
train.csv         Dataset used by the script
data/             Additional dataset files
```

## Run locally

Requirements: Python 3.10+.

```bash
git clone https://github.com/RezaAshrafii/snappfood-sentiment-classifier.git
cd snappfood-sentiment-classifier
python -m venv .venv

# Windows PowerShell
.\.venv\Scripts\Activate.ps1

# macOS/Linux
# source .venv/bin/activate

pip install -r requirements.txt
python main.py
```

The script prints the evaluation metrics and confusion matrix to the terminal. Results depend on the supplied dataset and the fixed train/test split; they should not be interpreted as production performance.

## Limitations and next steps

- The dataset is small and its labelling protocol is not yet documented.
- The split is a single holdout rather than cross-validation.
- Persian normalization, class balancing and error analysis can be improved.
- A production model would need a locked dataset version, experiment tracking and a separate unseen test set.

## License

No license has been declared yet. Until one is added, treat the source and dataset as all rights reserved.
