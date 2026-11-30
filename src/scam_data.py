import argparse
import hashlib
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import pandas as pd
from sklearn.model_selection import train_test_split

from split_data import ROOT, SEED, SOURCE
from src.preprocessing import clean_for_model


CHALLENGE_PATH = ROOT / "data" / "challenge" / "challenge.csv"
LOCAL_COLUMNS = ["text", "label", "source", "category", "notes"]
CHALLENGE_SIZE = 120
INDIA_SOURCE_SHA256 = "b1d78936cc18c0251d2f865f7ce190e9caccbb0164489624ba7507bc80303901"
INDIA_REVIEW_LABELS = ROOT / "data" / "benchmarks" / "india_review_labels.csv"


def write_reviewed_india(source: Path, destination: Path) -> None:
    """Apply the published project review labels to the pinned Indian corpus."""
    if hashlib.sha256(source.read_bytes()).hexdigest() != INDIA_SOURCE_SHA256:
        raise ValueError("The Indian corpus differs from the file used for the reviewed labels.")
    messages = pd.read_csv(source, keep_default_na=False)
    labels = pd.read_csv(INDIA_REVIEW_LABELS, keep_default_na=False)
    if len(labels) != CHALLENGE_SIZE or labels["row_index"].duplicated().any():
        raise ValueError("Reviewed labels must identify 120 distinct source rows.")
    labels["text"] = messages.loc[labels["row_index"], "text"].map(
        lambda text: " ".join(text.split())
    ).tolist()
    labels["source"] = "india_public_reviewed"
    labels["notes"] = labels["row_index"].map(lambda index: f"Content review of source row {index} (zero-based)")
    payload = labels[LOCAL_COLUMNS].to_csv(index=False, lineterminator="\n").encode("utf-8")
    if destination.exists() and destination.read_bytes() != payload:
        raise FileExistsError(f"Refusing to replace a different reviewed CSV at {destination}.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(payload)


def read_public_sms(path: Path) -> pd.DataFrame:
    """Read Mishra and Soni's labeled public SMS dataset."""
    if path.suffix.lower() == ".zip":
        with ZipFile(path) as archive:
            csv_names = [name for name in archive.namelist() if Path(name).name.lower() == "dataset_5971.csv"]
            if len(csv_names) != 1:
                raise ValueError("The public SMS ZIP must contain one Dataset_5971.csv.")
            content = archive.read(csv_names[0])
    else:
        content = path.read_bytes()
    try:
        rows = pd.read_csv(BytesIO(content), encoding="utf-8-sig", keep_default_na=False)
    except UnicodeDecodeError:
        rows = pd.read_csv(BytesIO(content), encoding="cp1252", keep_default_na=False)
    rows.columns = rows.columns.str.strip().str.lower()
    if not {"label", "text"}.issubset(rows.columns):
        raise ValueError("The public SMS CSV must contain LABEL and TEXT columns.")
    rows = rows[["text", "label"]].copy()
    rows["label"] = rows["label"].str.strip().str.lower().map({"smishing": "scam", "ham": "legit"})
    rows = rows.loc[rows["label"].notna() & rows["text"].str.len().between(1, 500)].copy()
    rows["source"] = "mendeley_sms"
    rows["category"] = rows["label"].map({"scam": "smishing", "legit": "ham"})
    rows["notes"] = ""
    if set(rows["label"]) != {"scam", "legit"}:
        raise ValueError("The public SMS CSV must include both ham and smishing.")
    return rows


def unique_messages(rows: pd.DataFrame) -> pd.DataFrame:
    """Group messages that reduce to the same model input before splitting."""
    rows = rows.copy()
    rows["key"] = rows["text"].map(clean_for_model)
    counts = rows.groupby("key")["label"].transform("nunique")
    return rows.loc[rows["key"].ne("") & counts.eq(1)].drop_duplicates("key")


def prepare_scam_data(
    public_path: Path, local_path: Path, challenge_path: Path, *, external_challenge: bool = False
) -> tuple[dict, dict]:
    """Freeze the collected challenge set, then prepare source-stratified splits."""
    local = pd.read_csv(local_path, encoding="utf-8-sig", keep_default_na=False)
    if not set(LOCAL_COLUMNS).issubset(local.columns):
        raise ValueError("The local CSV must contain text, label, source, category, notes.")
    local = local[LOCAL_COLUMNS].copy()
    local["label"] = local["label"].str.strip().str.lower()
    if set(local["label"]) != {"scam", "legit"}:
        raise ValueError("Local labels must be scam or legit, with examples of both.")
    if local["source"].str.strip().str.lower().eq("synthetic").any():
        raise ValueError("Use independently collected or authored examples for Pool C.")
    local["source"] = "india_public_reviewed" if external_challenge else "india_collected"
    local = unique_messages(local)
    if external_challenge:
        if len(local) != CHALLENGE_SIZE or local["label"].value_counts().min() < 30:
            raise ValueError("The external challenge needs 120 unique reviewed rows and at least 30 of each label.")
        local_training, challenge = local.iloc[:0], local
    else:
        if len(local) < 400:
            raise ValueError(f"Pool C needs 400 unique, labeled messages after normalization. Found {len(local)}.")
        if local["label"].value_counts().min() < CHALLENGE_SIZE // 2:
            raise ValueError("Pool C needs enough examples of each label for a representative holdout.")
        local_training, challenge = train_test_split(
            local, test_size=CHALLENGE_SIZE, stratify=local["label"], random_state=SEED
        )

    public = read_public_sms(public_path)
    sms = pd.read_csv(SOURCE, keep_default_na=False)
    sms = sms.loc[sms["label_encoded"].eq(0), ["message"]].rename(columns={"message": "text"})
    sms = sms.assign(label="legit", source="uci_sms", category="ham", notes="")

    payload = challenge[LOCAL_COLUMNS].to_csv(index=False, lineterminator="\n").encode("utf-8")
    challenge_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with challenge_path.open("xb") as file:
            file.write(payload)
    except FileExistsError:
        if challenge_path.read_bytes() != payload:
            raise ValueError(f"The frozen challenge set differs from the requested split: {challenge_path}")

    pool = unique_messages(pd.concat([local_training, public, sms], ignore_index=True))
    pool = pool.loc[~pool["key"].isin(challenge["key"])]
    strata = pool["source"] + "|" + pool["label"]
    train, remainder = train_test_split(pool, test_size=0.30, stratify=strata, random_state=SEED)
    validation, test = train_test_split(
        remainder, test_size=0.50, stratify=remainder["source"] + "|" + remainder["label"], random_state=SEED
    )
    hashes = {
        name: hashlib.sha256(path.read_bytes()).hexdigest()
        for name, path in {"uci_sms": SOURCE, "public_sms": public_path, "india_collected": local_path, "challenge": challenge_path}.items()
    }
    return {"train": train, "val": validation, "test": test, "challenge": challenge}, hashes


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Rebuild the reviewed Indian SMS challenge input.")
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    write_reviewed_india(args.source, args.destination)
