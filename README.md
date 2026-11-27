# ScamShield

ScamShield is a college mini project that estimates the risk of a pasted SMS, chat message, or email. The Streamlit app runs a Logistic Regression text classifier and a set of scam-indicator rules. It displays the combined risk score, the features that raised the model estimate, and the phrases that matched the rules.

## Run locally

The pinned environment was developed with Python 3.14. From the project root, install the dependencies in a virtual environment:

~~~bash
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
~~~

If the project copy does not contain the two original model files in the models directory, build them from the included cleaned SMS data first:

~~~bash
python split_data.py
python src/train.py
~~~

Start the app and run the tests:

~~~bash
python -m streamlit run app.py
python -m pytest
~~~

The same tests can run with Python's standard test runner:

~~~bash
python -m unittest discover -s tests
~~~

Select **Analyze Message** to try one of the five examples, including a bank OTP notification and a UPI refund request. The app uses the first 2,000 characters. The result is **Insufficient information** when the model recognizes no features and the rules match nothing.

## How it works

- The original SMS model uses Porter stemming, word TF-IDF and Logistic Regression. The candidate model adds character TF-IDF and uses a shared normalizer for training and inference.
- The scanner uses [config/rules.yaml](config/rules.yaml) for phrase patterns, score caps and combination bonuses. Its structural URL analysis uses the parsed hostname and retains the original text ranges for highlighting.
- The default app combines 40% of the ML estimate and 60% of the capped rule score. It rounds scores before applying the 35 and 65 thresholds. When a validated candidate and matching evaluation artifacts are present, the app can use the tuned settings instead.
- **This verdict is wrong** opens an optional correction form. Review the suggested redacted text before saving it to the local feedback CSV. Corrections are for review and do not feed directly into training.

## Evaluation

### Phase 1 SMS spam baseline

~~~bash
python split_data.py
python -m src.evaluate
~~~

The seeded split removes duplicate preprocessed messages before dividing the corpus into train, validation and test. The script fits TF-IDF on train and writes the three-way comparison to [reports/ablation_table.csv](reports/ablation_table.csv). [reports/metrics.json](reports/metrics.json) records cutoffs and confusion matrices. These figures describe SMS spam classification with the original rules.

### Modern scam evaluation

The public-data experiment uses the SMS phishing corpus for training and the Indian corpus for external evaluation. The [review labels](data/benchmarks/india_review_labels.csv) select 120 messages from a pinned snapshot of the [Indian SMS dataset](https://huggingface.co/datasets/anmolshrivastav/scam-ham-india). The publisher mixes collected and synthetic examples and uses a broad spam label. The review labels separate scam scenarios from benign promotions, notices and chats.

To reproduce that experiment with the public files in the raw data directory:

~~~bash
python -m src.scam_data data/raw/scam_hum_india.csv data/raw/india_messages.csv
python -m src.train_scam --public data/raw/Dataset_5971.zip --local data/raw/india_messages.csv --external-challenge
python -m src.tune_risk --public data/raw/Dataset_5971.zip --local data/raw/india_messages.csv --external-challenge
~~~

The tuning command records final metrics once per report directory. The report records which model and scoring settings the app can load.

### Optional project-collected data

1. Put the public Dataset_5971 archive from Mishra and Soni's CC BY 4.0 SMS phishing dataset in the raw data directory. The importer uses the smishing and ham labels. [Mendeley dataset](https://doi.org/10.17632/f45bkkt8pr.1)
2. Provide at least 400 unique, redacted and labeled Indian-context messages. The CSV header is **text,label,source,category,notes**. Use **scam** or **legit** for the label. The script freezes 120 messages for the challenge set.
3. Run the following commands from the project root.

~~~bash
python -m src.train_scam --public data/raw/Dataset_5971.zip --local data/raw/india_messages.csv
python -m src.tune_risk --public data/raw/Dataset_5971.zip --local data/raw/india_messages.csv
~~~

The training script compares Logistic Regression, Multinomial Naive Bayes and Linear SVC in five-fold cross-validation. It saves the candidate, model and data hashes, and challenge-set comparison. The tuning script selects weights and thresholds on validation and freezes the configuration before scoring the final test and challenge sets. It writes metrics, charts and a local error log under the Phase 3 reports directory.

See [the project report](reports/REPORT.md) for the architecture, baseline results, error analysis and limitations.
