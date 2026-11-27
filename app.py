import hashlib
import html
import json
from pathlib import Path

import streamlit as st

from src.feedback import FEEDBACK_PATH, LABELS, redact_feedback, save_feedback
from src.indicators import RULES_PATH, RuleMatch
from src.predictor import ScamShieldPredictor


ROOT = Path(__file__).resolve().parent
OVERVIEW = "🛡️ Home / Overview"
ANALYZE = "🔍 Analyze Message"
MODEL_INFO = "📊 Model & Dataset Info"
LIMITATIONS = "⚠️ About & Limitations"
EXAMPLES = {
    "Bank OTP notification": "Your OTP is [code] for your sign-in. Never share your OTP with anyone.",
    "Delivery update": "Your parcel was delivered this morning. The delivery receipt is in your account.",
    "UPI refund request": "Scan the QR code and enter your UPI PIN to receive your refund.",
    "Account-block KYC request": (
        "Your bank account will be blocked today. Update your KYC and enter your OTP "
        "immediately at https://sbi-verify.example/kyc."
    ),
    "Promotional offer": "Weekend sale. Save 20 percent on selected items in store.",
}
ICONS = {"Legitimate": "🟢", "Suspicious": "🟡", "Potential Scam": "🔴", "Insufficient information": "⚪"}


def load_json(path: Path) -> dict:
    """Read one project configuration or report."""
    return json.loads(path.read_text(encoding="utf-8"))


@st.cache_resource
def get_predictor() -> tuple[ScamShieldPredictor, bool]:
    """Use the validated candidate when all matching evaluation artifacts are present."""
    pipeline = ROOT / "models" / "ml_pipeline.joblib"
    metadata = ROOT / "models" / "metadata.json"
    config = ROOT / "config" / "risk_tuned.yaml"
    evaluation = ROOT / "reports" / "phase3" / "metrics.json"
    if all(path.is_file() for path in (pipeline, metadata, config, evaluation)):
        try:
            training = load_json(metadata)
            metrics = load_json(evaluation)
            model_hash = hashlib.sha256(pipeline.read_bytes()).hexdigest()
            rules_hash = hashlib.sha256(RULES_PATH.read_bytes()).hexdigest()
            ready = (
                training.get("challenge_acceptance_passed")
                and training.get("model_sha256") == metrics.get("model_sha256") == model_hash
                and training.get("dataset_sha256") == metrics.get("dataset_sha256")
                and metrics.get("rules_sha256") == rules_hash
                and metrics.get("config") == load_json(config)
            )
            if ready:
                predictor = ScamShieldPredictor(pipeline_path=pipeline, risk_config=config)
                predictor.model_version = f"scam-{model_hash[:12]}"
                return predictor, True
        except (OSError, ValueError):
            pass
    return ScamShieldPredictor(), False


def highlight_matches(text: str, matches: tuple[RuleMatch, ...]) -> str:
    """Escape the input and highlight combined ranges in the message."""
    ranges: list[tuple[int, int]] = []
    for start, end in sorted(match.span for match in matches):
        if ranges and start <= ranges[-1][1]:
            ranges[-1] = (ranges[-1][0], max(end, ranges[-1][1]))
        else:
            ranges.append((start, end))
    chunks = []
    cursor = 0
    for start, end in ranges:
        chunks.extend((html.escape(text[cursor:start]), "<mark>", html.escape(text[start:end]), "</mark>"))
        cursor = end
    chunks.append(html.escape(text[cursor:]))
    return '<div style="white-space: pre-wrap; overflow-wrap: anywhere">' + "".join(chunks) + "</div>"


def use_example() -> None:
    """Put the selected demo example into the message widget."""
    choice = st.session_state["example_choice"]
    if choice is not None:
        st.session_state["message_input"] = EXAMPLES[choice]


def show_feedback(text: str, verdict: str, model_version: str) -> None:
    """Offer a reviewed copy of a message for optional local feedback."""
    identity = hashlib.sha256(f"{verdict}\n{text}".encode()).hexdigest()[:16]
    with st.expander("This verdict is wrong"):
        if st.session_state.get("feedback_saved") == identity:
            st.success("Feedback saved.")
            return
        with st.form(f"feedback_{identity}"):
            st.caption("Review the text and remove names or private details before saving this correction locally.")
            reviewed = st.text_area("Message to save", value=redact_feedback(text), height=100)
            corrected = st.selectbox("Correct verdict", [label for label in LABELS if label != verdict])
            submitted = st.form_submit_button("Save correction")
        if submitted:
            try:
                save_feedback(reviewed, verdict, corrected, model_version, FEEDBACK_PATH)
            except (OSError, ValueError) as exc:
                st.error(f"Could not save feedback. {exc}")
            else:
                st.session_state["feedback_saved"] = identity
                st.success("Feedback saved.")


def show_analysis(predictor: ScamShieldPredictor, candidate_active: bool) -> None:
    """Render the message analysis and allow a user to submit feedback."""
    st.title("Analyze a message")
    st.caption("Model: public smishing corpus" if candidate_active else "Model: original SMS spam corpus")
    st.selectbox("Try an example", list(EXAMPLES), index=None, key="example_choice", on_change=use_example)
    message = st.text_area("Message", key="message_input", height=150, placeholder="Paste an SMS, chat message, or email")
    st.caption("Remove actual OTPs, passwords, account numbers and other private details before pasting.")
    if st.button("Run Risk Analysis", type="primary"):
        if not message.strip():
            st.warning("Enter a message to analyze.")
        else:
            with st.spinner("Analyzing message"):
                report = predictor.analyze(message)
                terms = predictor.explain(report["message"])
                st.session_state["analysis"] = (message, report, terms)

    last = st.session_state.get("analysis")
    if last is None or last[0] != message:
        return
    _, report, terms = last
    risk = report["risk_report"]
    rules = report["rule_results"]
    score, verdict = risk["risk_score"], risk["verdict"]
    st.subheader(f"{ICONS[verdict]} {verdict}")
    if score is not None:
        st.progress(score / 100, text=f"Risk score {score}/100")
    st.write(risk["explanation"])
    if report["truncated"]:
        st.caption("Analysis covers the first 2,000 characters.")

    ml_col, rules_col = st.columns(2)
    with ml_col:
        st.markdown("#### What the model noticed")
        if score is not None:
            signal = "scam" if candidate_active else "spam"
            st.caption(f"ML {signal} estimate {risk['ml_probability']:.1%}")
        for term in terms:
            st.text(f"{term.term} ({term.feature_type})  +{term.contribution:.2f}")
        st.caption("Feature contributions are in model log-odds." if terms else "No recognized features raised the model estimate.")
    with rules_col:
        st.markdown("#### What the rules found")
        st.caption(f"Rule score {rules['summary']['aggregate_rule_score']}/100")
        details = [item for key, item in rules.items() if key != "summary" and item["detected"]]
        for item in details:
            with st.expander(item["name"], expanded=True):
                for term in item["matched_terms"]:
                    st.text(term)
                for flag in item.get("sub_indicators", ()):
                    st.caption(flag)
        for combo in rules["summary"]["combinations"]:
            st.caption(f"{combo['reason']} (+{combo['bonus']} points before the total cap)")
        if not details:
            st.caption("No configured indicators matched.")

    if rules["summary"]["matches"]:
        st.markdown("#### Matches in your message")
        st.markdown(highlight_matches(report["message"], rules["summary"]["matches"]), unsafe_allow_html=True)
    if risk["calculation_steps"]:
        with st.expander("View scoring calculation"):
            st.table(risk["calculation_steps"])
    st.caption("ScamShield provides guidance from limited training data and message text. Verify unexpected requests through an official channel.")
    show_feedback(report["message"], verdict, predictor.model_version)


st.set_page_config(page_title="ScamShield", page_icon="🛡️", layout="wide")
st.sidebar.title("🛡️ ScamShield")
page = st.sidebar.radio("Navigation", [OVERVIEW, ANALYZE, MODEL_INFO, LIMITATIONS])
st.sidebar.caption("Analysis runs in memory. Saving a correction writes the reviewed text to a local CSV.")

if page == OVERVIEW:
    st.title("ScamShield")
    st.write("Assess scam risk in an SMS, chat message, or email.")
    model_col, rule_col = st.columns(2)
    with model_col:
        st.markdown("### Text classifier")
        st.write("A Logistic Regression model scores the wording using TF-IDF features.")
    with rule_col:
        st.markdown("### Scam indicators")
        st.write("Rules look for risky requests, pressure, threats, and suspicious link structure.")
    st.write("The risk engine combines both signals. Open **Analyze Message** to try a built-in example.")

elif page == ANALYZE:
    try:
        active_predictor, using_candidate = get_predictor()
    except (OSError, ValueError) as error:
        st.error(f"Could not load a model. See the setup steps in README.md. {error}")
    else:
        show_analysis(active_predictor, using_candidate)

elif page == MODEL_INFO:
    st.title("Model and dataset")
    st.write("The Phase 1 benchmark used the UCI SMS Spam Collection. Its labels distinguish spam from ordinary SMS.")
    baseline = ROOT / "reports" / "metrics.json"
    if baseline.is_file():
        report = load_json(baseline)
        st.markdown(f"### Phase 1 baseline on {report['split_counts']['test']} held-out SMS messages")
        st.table([
            {"System": name, "Spam precision": f"{row['precision']:.1%}", "Spam recall": f"{row['recall']:.1%}",
             "Spam F1": f"{row['f1']:.1%}", "Average precision": f"{row['pr_auc_average_precision']:.1%}"}
            for name, row in report["systems"].items()
        ])
    evaluation = ROOT / "reports" / "phase3" / "metrics.json"
    if evaluation.is_file():
        report = load_json(evaluation)
        st.markdown("### Scam evaluation")
        if report.get("external_challenge"):
            st.caption("The Indian-context challenge is a reviewed sample from a public corpus that mixes collected and synthetic examples.")
        st.table([
            {"Split": row["split"], "System": row["system"], "Scam F1": f"{row['f1']:.1%}",
             "Scam recall": f"{row['recall']:.1%}", "Average precision": f"{row['pr_auc_average_precision']:.1%}"}
            for row in report["holdout_metrics"]
        ])
    else:
        st.info("Modern scam evaluation is pending the labeled project datasets.")

else:
    st.title("About and limitations")
    st.write("ScamShield is an educational project that estimates message risk from text and link structure.")
    st.markdown(
        "- The baseline classifier was trained on English SMS spam labels. Modern Indian scams require their own labeled evaluation.\n"
        "- Hindi, Hinglish, very short messages, and unusual wording can be difficult to evaluate.\n"
        "- The app has no sender identity or reputation data. It examines link structure without visiting the destination.\n"
        "- A low risk score means the visible text raised few signals. Verify unexpected requests independently."
    )
