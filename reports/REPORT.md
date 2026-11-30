# ScamShield project report

ScamShield is a Streamlit application for assessing scam risk from message text. It combines a Logistic Regression classifier with a configurable rule engine and shows the evidence behind each verdict.

## Architecture

Three scored bands are available when the message provides usable evidence. The output also has an **Insufficient information** state for messages that neither branch can assess.

~~~mermaid
flowchart TD
    A["Message in Streamlit"] --> B["Prediction coordinator"]
    B --> C["TF-IDF and Logistic Regression"]
    B --> D["Phrase and URL rules"]
    C -->|"Model estimate and features"| E["Risk engine"]
    D -->|"Rule score and matched phrases"| E
    E --> F["Risk band, score and evidence"]
~~~

The original model uses word features from a cleaned and stemmed message. The candidate adds character features and normalizes values such as URLs, money amounts and phone numbers. In both modes, the scanner checks phrase context, caps repeated indicators and scores selected combinations. Matched text is highlighted within the original input. The review form writes corrections to a local CSV when submitted.

## Data and evaluation status

The existing corpus is the UCI SMS Spam Collection. After deduplicating preprocessed inputs and excluding conflicting or empty rows, the Phase 1 split contained 3,589 training, 769 validation, and 770 test messages. The test partition contained 95 spam and 675 ordinary messages. TF-IDF was fitted only on the training partition.

The retrained model uses Mishra and Soni's SMS phishing corpus under CC BY 4.0, plus distinct benign rows from UCI. General spam rows from the phishing corpus were excluded because their label does not establish fraud. The resulting split contained 3,787 training, 811 validation and 812 test messages. The test set included 68 smishing and 744 benign messages. The source labels are research annotations. [SMS phishing corpus](https://doi.org/10.17632/f45bkkt8pr.1)

The external benchmark uses 120 rows from a pinned public Indian SMS corpus, evenly split between scam examples and benign examples. The publisher's spam label mixes promotions and scam scenarios, so the project reviewed the selected messages by content and assigned benchmark labels. The publisher mixes collected and synthetic examples and does not give per-row provenance. The review had no independent second annotator. These results describe a curated English-language benchmark. The corpus has no exact normalized overlap with the training split, and all 120 rows were kept out of fitting and tuning. [Indian corpus](https://huggingface.co/datasets/anmolshrivastav/scam-ham-india) · [Review label manifest](../data/benchmarks/india_review_labels.csv)

## Phase 1 ablation

All three systems used the same test partition. ML-only flagged at 50%. Rules-only and the original hybrid used a positive cutoff of 65/100. Hybrid **Suspicious** predictions are therefore below the positive cutoff in this table.

| System | Precision | Recall | F1 | Average precision | True negatives | False positives | False negatives | True positives |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ML only | 97.70% | 89.47% | 93.41% | 97.63% | 673 | 2 | 10 | 85 |
| Rules only | 0.00% | 0.00% | 0.00% | 38.91% | 675 | 0 | 95 | 0 |
| Hybrid | 100.00% | 4.21% | 8.08% | 96.37% | 675 | 0 | 91 | 4 |

Source data and cutoffs are recorded in [metrics.json](metrics.json) and [ablation_table.csv](ablation_table.csv).

## Retraining and held-out results

Five-fold training cross-validation selected balanced Logistic Regression with word unigrams and bigrams, character 3–4 grams, and neither stemming nor stopword removal. The original and retrained ML classifiers scored **54.21%** and **70.15%** F1 respectively at their default binary threshold on the same Indian-context benchmark. Tuning selected equal weights for ML and rules, a warning cutoff of 32, and a high-risk cutoff of 33. The validation Brier score favored the raw estimate, so sigmoid recalibration was skipped.

| Holdout | System | Accuracy | Scam precision | Scam recall | Scam F1 |
|---|---|---:|---:|---:|---:|
| Academic SMS, 812 | ML only | 99.63% | 100.00% | 95.59% | 97.74% |
| Academic SMS, 812 | Rules only | 96.43% | 95.35% | 60.29% | 73.87% |
| Academic SMS, 812 | Tuned hybrid | 99.63% | 100.00% | 95.59% | 97.74% |
| Indian-context, 120 | Original app | 55.00% | 87.50% | 11.67% | 20.59% |
| Indian-context, 120 | Tuned ML only | 64.17% | 65.45% | 60.00% | 62.61% |
| Indian-context, 120 | Tuned rules only | 79.17% | 92.68% | 63.33% | 75.25% |
| Indian-context, 120 | Tuned hybrid | 70.83% | 69.23% | 75.00% | 72.00% |

The tuned hybrid identified 45 of 60 scam examples and flagged 20 of 60 benign examples. The rules-only version found 38 scams and flagged three benign examples. The hybrid raised recall, while rules-only had higher precision, F1 and accuracy on this benchmark. The hybrid's F1 stayed at 72.00% when one highly similar benign message was excluded as a sensitivity check. Streamlit was verified to load the tuned hybrid and display the results. [Metrics](phase3/metrics.json) · [Ablation CSV](phase3/ablation_table.csv)

## Error analysis

The original hybrid marked 75 of 95 spam messages **Suspicious**, 16 **Legitimate**, and 4 **Potential Scam**. That gives 91 false negatives at the high-risk cutoff, of which 75 still received a warning. Its average precision of 96.37% alongside 4.21% high-risk recall shows how strongly the chosen cutoff affected this comparison. ML-only had 2 false positives and 10 false negatives on the same test split.

The following individual checks compare the original app output with the updated rules using the existing saved SMS classifier. They illustrate behavior on hand-picked inputs.

| Example | Original result | Updated result | Observed cause |
|---|---|---|---|
| Ordinary chat uses “fine,” “transfer the files,” and “now” | Suspicious, 43/100 | Legitimate, 1/100 | The contextual rules no longer count those words on their own. |
| Safety reminder says never to share an OTP or password | Potential Scam, 66/100 | Suspicious, 36/100 | The rules now score the reminder at zero. The original SMS classifier still raises the verdict. |
| Refund request asks the recipient to enter a UPI PIN | Suspicious, 62/100 | Potential Scam, 67/100 | The rules score a credential request paired with a refund. |
| Punctuation-only input | Legitimate, 2/100 | Insufficient information | The app reports that it has no model features or rule matches. |

On the external benchmark the tuned hybrid's 20 false alarms were promotions (14) and ordinary service or safety notices (6). It missed seven job scams, five account-threat scams, and three credential scams. On the original demo messages the tuned app rated the ordinary chat 0/100 and the OTP safety reminder 26/100, both **Legitimate**. It rated the UPI refund request 52/100, **Potential Scam**. Local error details include the split, system, score, matched phrases and ML features.

## Limitations

- The active model learned from a public SMS research corpus. The external benchmark is balanced, hand-reviewed and partly synthetic. Accuracy on current, independently verified Indian scam traffic remains unmeasured.
- Short messages, Hindi, Hinglish and unfamiliar wording may supply little usable evidence.
- The app has no sender identity or reputation data. URL checks inspect structure without visiting destinations.
- Only the first 2,000 characters are analyzed. A relevant request may occur later in a long message.
- Rule tests cover selected phrase and character variations. They do not establish robustness against every form of obfuscation.
