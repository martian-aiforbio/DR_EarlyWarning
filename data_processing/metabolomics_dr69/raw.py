"""
Metabolomics cohort, 69 patients (non-DM vs PDR): raw file locations and readers.
  血液代谢组学原始数据.xlsx (plasma): sheet "+临床信息" (sample ID / name / group / sex / age),
      sheet "5-Group Label" (raw peak areas)
  玻璃体原始数据.xlsx (vitreous): sheet "+临床信息" (sample ID / name / group, metabolites from column 31;
      only cohort-normalised values are available)
"""
import pandas as pd

from data_processing.common import DATA_ROOT, die

RAW = DATA_ROOT / "metabolomics_data"
PLA = RAW / "血液代谢组学原始数据.xlsx"
VIT = RAW / "玻璃体原始数据.xlsx"
INFO = dict(cohort="metabolomics_dr69", omics="metabolomics", short="M",
            classes=["non-DM", "PDR"], fluids=["plasma", "vitreous"])


def key(s):  # harmonised sample ID, e.g. Pla_130_20191213
    return s.astype(str).str.extract(r"((?:Pla|Vitreum)_\d+_\d+)")[0]


def read_block(path, sheet, first):
    """First 5 rows are annotations (ID / m/z / retention time / name / KEGG); metabolites start at column `first`;
    rows are indexed by sample ID."""
    df = pd.read_excel(path, sheet_name=sheet, header=None)
    ids = "ID" + df.iloc[0, first:].astype(int).astype(str)
    X = df.iloc[5:, first:].apply(pd.to_numeric, errors="coerce")
    X.columns, X.index = ids, key(df.iloc[5:, 0])
    fdict = df.iloc[:5, first:].T.set_axis(["id", "mz", "rt", "name", "kegg"], axis=1).assign(feature=ids)
    return X[X.index.notna()], fdict[["feature", "id", "mz", "rt", "name", "kegg"]].reset_index(drop=True)


def read_plasma():
    return read_block(PLA, "5-Group Label", 3)


def read_vitreous():
    head = pd.read_excel(VIT, sheet_name="+临床信息", header=None, nrows=5)
    if head.iloc[4, 30] != "C00009" or pd.notna(head.iloc[4, 29]):
        die("vitreous sheet +临床信息: metabolites do not start at the expected column")
    return read_block(VIT, "+临床信息", 30)
