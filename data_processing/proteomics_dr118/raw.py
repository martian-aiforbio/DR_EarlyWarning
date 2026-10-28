"""
Proteomics cohort, 118 patients (non-DM / non-DR / PDR): raw file locations and readers.
  matrix data/clinical_data 疾病分组(1).csv: group, sample IDs, CM_VEGF (pre-op anti-VEGF), age, sex
  Medical History (1).csv: medical history (RVO, diabetic retinopathy), used for exclusion
  matrix data/Plasma_proteomics.xlsx, Vitreous_proteomics.xlsx: Olink "NPX Data" sheet (already log2)
"""
import pandas as pd

from data_processing.common import DATA_ROOT, die

RAW = DATA_ROOT / "proteomics_data"
CLIN, MH = RAW / "matrix data/clinical_data 疾病分组(1).csv", RAW / "Medical History (1).csv"
PLA, VIT = RAW / "matrix data/Plasma_proteomics.xlsx", RAW / "matrix data/Vitreous_proteomics.xlsx"
INFO = dict(cohort="proteomics_dr118", omics="proteomics", short="P",
            classes=["non-DM", "non-DR", "PDR"], fluids=["plasma", "vitreous"])


def norm_id(s):  # 1001.0001 -> 1001.00010 (Excel dropped the trailing zeros)
    p = s.astype(str).str.strip().str.split(".", n=1, expand=True)
    return p[0] + "." + p[1].str.ljust(5, "0")


def read_npx(path):
    """NPX Data sheet: rows 3-6 = Panel / Assay / Uniprot ID / OlinkID; sample rows run until the first empty row;
    only OID columns are features. Returns the feature matrix (rows = sample ID), the protein dictionary and the
    number of panels with a QC Warning per sample."""
    df = pd.read_excel(path, sheet_name="NPX Data", header=None)
    if df.iloc[2:6, 0].tolist() != ["Panel", "Assay", "Uniprot ID", "OlinkID"]:
        die(f"{path.name}: unexpected header layout")
    head = df.iloc[2:6, 1:].T.set_axis(["panel", "assay", "uniprot", "olink_id"], axis=1)
    feat = head.index[head.olink_id.astype(str).str.startswith("OID")]
    end = df.index[(df.index > 6) & df[0].isna()][0]
    body = df.iloc[7:end].set_index(0)
    X = body[feat].apply(pd.to_numeric, errors="coerce").set_axis(head.loc[feat, "olink_id"], axis=1)
    n_warn = (body[head.index[head.assay == "QC Warning"]] == "Warning").sum(axis=1)
    return X, head.loc[feat].reset_index(drop=True), n_warn
