import csv
import gzip
from dataclasses import dataclass
from io import BytesIO, TextIOWrapper
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.special import softmax


ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / "outputs" / "streamlit"
MODEL_PATH = ASSETS / "model_anfis.npz"
EXAMPLE_PATH = ASSETS / "contoh_ekspresi.csv"
MODEL_NAMES = ("Varian GA", "Varian pembanding")
LABELS = np.array(["Kontrol", "Alzheimer"])
SAMPLE_HEADERS = {"sample_id", "gsm", "sampel", "sample"}


@dataclass(frozen=True)
class Prediction:
    pc: np.ndarray
    distances: np.ndarray
    membership: np.ndarray
    activation: np.ndarray
    rule_weights: np.ndarray
    local_scores: np.ndarray
    contributions: np.ndarray
    scores: np.ndarray


@dataclass(frozen=True)
class Model:
    probes: np.ndarray
    median: np.ndarray
    scaler_mean: np.ndarray
    scaler_scale: np.ndarray
    pca_mean: np.ndarray
    pca_components: np.ndarray
    centers: np.ndarray
    widths: np.ndarray
    coefficients: np.ndarray
    fuzzifier: float
    threshold: float

    @classmethod
    def load(cls, path=MODEL_PATH):
        with np.load(path, allow_pickle=False) as data:
            return cls(
                probes=data["probes"],
                median=data["median"],
                scaler_mean=data["scaler_mean"],
                scaler_scale=data["scaler_scale"],
                pca_mean=data["pca_mean"],
                pca_components=data["pca_components"],
                centers=data["centers"],
                widths=data["widths"],
                coefficients=data["coefficients"],
                fuzzifier=float(data["fuzzifier"]),
                threshold=float(data["threshold"]),
            )

    def predict(self, expression):
        values = expression.loc[:, self.probes].to_numpy(dtype=float)
        available = np.isfinite(values)
        if not available.any(axis=1).all():
            sample = expression.index[np.flatnonzero(~available.any(axis=1))[0]]
            raise ValueError(f"Sampel {sample} tidak memiliki nilai ekspresi yang dapat digunakan.")
        with np.errstate(over="ignore", invalid="ignore"):
            filled = np.where(available, values, self.median)
            standard = (filled - self.scaler_mean) / self.scaler_scale
            pc = (standard - self.pca_mean) @ self.pca_components.T
            distances_squared = cdist(pc, self.centers, "sqeuclidean")
            log_activation = -distances_squared[:, None, :] / (2 * self.widths**2)
            features = np.column_stack((np.ones(len(pc)), pc))
            local_scores = np.einsum("np,mkp->nmk", features, self.coefficients)
        if not np.isfinite(log_activation).all() or not np.isfinite(local_scores).all():
            raise ValueError("Nilai ekspresi di luar rentang numerik model. Periksa skala data masukan.")

        near_center = distances_squared == 0
        exact = near_center.any(axis=1)
        membership = np.zeros_like(distances_squared)
        membership[~exact] = softmax(
            -np.log(distances_squared[~exact]) / (self.fuzzifier - 1), axis=1
        )
        membership[exact] = near_center[exact] / near_center[exact].sum(axis=1, keepdims=True)
        rule_weights = softmax(log_activation, axis=2)
        contributions = rule_weights * local_scores
        return Prediction(
            pc=pc,
            distances=np.sqrt(distances_squared),
            membership=membership,
            activation=np.exp(log_activation),
            rule_weights=rule_weights,
            local_scores=local_scores,
            contributions=contributions,
            scores=contributions.sum(axis=2),
        )


def _require_probes(available, expected):
    absent = pd.Index(expected).difference(available, sort=False)
    if len(absent):
        missing_examples = ", ".join(absent[:3])
        raise ValueError(
            f"Ditemukan {len(expected) - len(absent)} dari {len(expected)} ID probe model. "
            f"Contoh ID yang belum ada: {missing_examples}. "
            "Gunakan ID probe Illumina GPL6947 atau unduh contoh format."
        )


def read_expression(payload, probes):
    """Read probe-by-sample or sample-by-probe delimited expression data."""
    raw = BytesIO(payload)
    binary = gzip.GzipFile(fileobj=raw) if payload.startswith(b"\x1f\x8b") else raw
    with TextIOWrapper(binary, encoding="utf-8-sig", newline="") as source:
        heading = source.readline()
        separator = max(("\t", ",", ";"), key=heading.count)
        header = next(csv.reader([heading], delimiter=separator), [])
        if len(header) < 2 or any(not col.strip() for col in header):
            raise ValueError("Baris pertama perlu memuat nama kolom ekspresi dalam format CSV atau TSV.")
        normalized = [col.strip().upper() for col in header]
        if len(set(normalized)) != len(normalized):
            raise ValueError("Nama kolom atau ID sampel dalam file harus unik.")
        source.seek(0)
        required = set(probes)
        parse_options = dict(sep=separator, dtype="string", float_precision="round_trip")

        if any(col.startswith("ILMN_") for col in normalized):
            _require_probes(normalized, probes)
            sample_column = next((col for col in header if col.strip().casefold() in SAMPLE_HEADERS), None)
            matrix = pd.read_csv(
                source,
                usecols=lambda col: col.strip().upper() in required or col == sample_column,
                **parse_options,
            )
            if sample_column is not None:
                matrix = matrix.set_index(sample_column)
                matrix.index = matrix.index.str.strip()
            else:
                matrix.index = [f"Sampel {i}" for i in range(1, len(matrix) + 1)]
            matrix.columns = matrix.columns.str.strip().str.upper()
        else:
            matches = []
            for chunk in pd.read_csv(source, chunksize=2048, **parse_options):
                row_probes = chunk.iloc[:, 0].str.strip().str.upper()
                keep = row_probes.isin(required)
                if keep.any():
                    subset = chunk.loc[keep].iloc[:, 1:]
                    subset.index = row_probes[keep]
                    matches.append(subset)
            selected = pd.concat(matches) if matches else pd.DataFrame()
            _require_probes(selected.index, probes)
            if not selected.index.is_unique:
                raise ValueError("Setiap ID probe model harus muncul satu kali.")
            matrix = selected.T
            matrix.index = matrix.index.str.strip()

    if matrix.empty:
        raise ValueError("File belum berisi sampel.")
    if matrix.index.hasnans or (matrix.index == "").any() or not matrix.index.is_unique:
        raise ValueError("Setiap sampel memerlukan ID yang terisi dan unik.")

    matrix = matrix.loc[:, probes].apply(lambda column: column.str.strip()).replace("", pd.NA)
    if separator == ";":
        matrix = matrix.apply(lambda column: column.str.replace(",", ".", regex=False))
    numeric = matrix.apply(pd.to_numeric, errors="coerce")
    invalid = matrix.notna() & numeric.isna()
    if invalid.to_numpy().any():
        row, col = np.argwhere(invalid.to_numpy())[0]
        raise ValueError(f"Nilai ekspresi pada sampel {matrix.index[row]}, probe {matrix.columns[col]}, harus berupa angka.")
    return numeric.astype(float).replace([np.inf, -np.inf], np.nan)
