# JobCheck

JobCheck is a small machine-learning project that flags job listings that look fraudulent.
It reads the text of a listing (title, company profile, description, requirements, benefits) and estimates how likely
it is to be a scam.

- **Model:** TF-IDF features (single words and word pairs) and logistic regression.
- **Data:** `data/jobs_sample.csv`, 4,000 listings from the public EMSCAD dataset ("Real or Fake Job Posting"), about
  5% of them fraudulent. The text fields are shortened to keep the file small.
- **Headline metric:** F1 on the fraudulent class. Accuracy is misleading here: always answering "real" already scores
  about 95%.

## How to run it

```bash
pip install -r requirements.txt
python -m pytest             # run the tests
python -m src.train          # train the model
python -m src.evaluate       # print the metrics
```

All settings live in `config.yaml`.

## Team

- Alex (ML engineer)
