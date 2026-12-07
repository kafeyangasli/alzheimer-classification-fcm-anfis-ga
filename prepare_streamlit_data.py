import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.feature_selection import f_classif
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from anfis_inference import ASSETS, EXAMPLE_PATH, MODEL_PATH, ROOT, Model


DATA = ROOT / "dataset"
SPLIT = DATA / "split"
REPORT = ROOT / "outputs" / "alzheimer-gse63060-course-report"
SEED = 42


def load_cohort():
    metadata = pd.read_csv(DATA / "GSE63060_series_metadata.csv", dtype=str, keep_default_na=False)
    metadata = metadata.set_index("sample_id")
    if not metadata.index.is_unique:
        raise ValueError("ID sampel pada metadata harus unik.")
    matrix = pd.read_csv(DATA / "GSE63060_normalized.txt.gz", sep="\t", index_col="ID_REF", low_memory=False)

    # Match the recovery described in the notebook for the split source line.
    broken = np.flatnonzero(matrix.index == "ILMN_2315789")
    if len(broken) == 1:
        row = broken[0]
        if row + 1 < len(matrix) and matrix.iloc[row].isna().all() and pd.isna(matrix.index[row + 1]):
            remainder = pd.to_numeric(matrix.iloc[row + 1], errors="coerce")
            if not np.isfinite(remainder).all():
                raise ValueError("Baris lanjutan ILMN_2315789 berisi nilai tidak valid.")
            matrix.iloc[row] = remainder

    matrix = matrix.loc[matrix.index.to_series().str.fullmatch(r"ILMN_\d+", na=False)]
    if not matrix.index.is_unique:
        raise ValueError("ID probe pada sumber harus unik.")
    matched = metadata.loc[matrix.columns.intersection(metadata.index)]
    samples = matched.loc[matched["status"].isin(["CTL", "AD"])].sort_index()
    if samples["subject_id"].eq("").any() or samples.groupby("subject_id")["status"].nunique().gt(1).any():
        raise ValueError("Periksa ID peserta dan label pada sumber metadata.")
    samples = samples.drop_duplicates("subject_id")
    expression = matrix.sort_index().loc[:, samples.index].T
    expression = expression.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    return expression, samples


def fit_transformation(train, labels):
    # Keep the notebook's selection, scaling, and PCA fit on development data.
    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    values = imputer.fit_transform(train)
    varying = np.flatnonzero(np.isfinite(values).all(axis=0) & (values.max(axis=0) > values.min(axis=0)))
    scores, _ = f_classif(values[:, varying], labels)
    usable = np.flatnonzero(~np.isnan(scores) & (scores >= 0))
    order = usable[np.argsort(-scores[usable], kind="stable")[:800]]
    selected = varying[order]
    if len(selected) != 800:
        raise ValueError("Data pengembangan memerlukan 800 probe ANOVA yang layak.")
    scaler = StandardScaler()
    standard = scaler.fit_transform(values[:, selected])
    pca = PCA(n_components=10, svd_solver="full").fit(standard)
    return dict(
        probes=train.columns[selected].to_numpy(dtype=str),
        median=imputer.statistics_[selected],
        scaler_mean=scaler.mean_,
        scaler_scale=scaler.scale_,
        pca_mean=pca.mean_,
        pca_components=pca.components_,
    )


def main():
    expression, samples = load_cohort()
    labels = samples["status"].map({"CTL": 0, "AD": 1}).astype(int).rename("label")
    train, test = train_test_split(expression, test_size=0.20, stratify=labels, random_state=SEED)
    train_labels = labels.loc[train.index]
    if (len(train), len(test), expression.shape[1]) != (199, 50, 38_323):
        raise ValueError("Ukuran hasil split berbeda dari notebook.")

    expected = pd.read_csv(REPORT / "prediksi_berpasangan.csv", dtype={"sample_id": str}).set_index("sample_id")
    saved_test = expected.loc[expected["partisi"].eq("uji_historis")]
    if set(saved_test.index) != set(test.index) or set(expected.index) != set(expression.index):
        raise ValueError("Sampel hasil split berbeda dari keluaran notebook.")
    if not expected["label"].equals(labels.loc[expected.index]) or not expected["gsm"].equals(samples.loc[expected.index, "gsm"]):
        raise ValueError("ID GEO atau label hasil split berbeda dari keluaran notebook.")

    folds = pd.Series(pd.NA, index=expression.index, dtype="Int64", name="lipatan_cv")
    splitter = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
    for fold, (_, validation) in enumerate(splitter.split(train, train_labels), start=1):
        folds.loc[train.index[validation]] = fold
    np.testing.assert_array_equal(folds.loc[train.index].astype(int), expected.loc[train.index, "lipatan"])

    saved = json.loads((REPORT / "inferensi_contoh.json").read_text(encoding="utf-8"))
    variants = [saved["model"][name] for name in ("Lebar GA", "Lebar dari pengali awal yang ditransfer")]
    with threadpool_limits(limits=1, user_api="blas"):
        transformation = fit_transformation(train, train_labels)

    parameters = dict(
        **transformation,
        centers=np.asarray(saved["pusat"]),
        widths=np.asarray([variant["lebar"] for variant in variants]),
        coefficients=np.asarray([variant["koefisien_intersep_dan_pc"] for variant in variants]),
        fuzzifier=2.25,
        threshold=saved["ambang_ad"],
    )

    # Stage the files and verify notebook parity before publishing the exports.
    with TemporaryDirectory(prefix="streamlit-prep-", dir=ROOT) as temporary:
        stage = Path(temporary)
        model_file = stage / MODEL_PATH.name
        np.savez_compressed(model_file, **parameters)
        model = Model.load(model_file)
        prediction = model.predict(test)
        saved_test = saved_test.loc[test.index]
        notebook_scores = saved_test[["skor_ga", "skor_transfer"]].to_numpy()
        np.testing.assert_allclose(prediction.scores, notebook_scores, rtol=0, atol=1e-9)
        np.testing.assert_array_equal(
            prediction.scores >= model.threshold,
            saved_test[["prediksi_ga", "prediksi_transfer"]].to_numpy(),
        )

        files = [(model_file, MODEL_PATH)]
        example_id = samples.index[samples["gsm"].eq(saved["contoh"][0]["gsm"])].item()
        example_file = stage / EXAMPLE_PATH.name
        test.loc[[example_id], model.probes].T.to_csv(
            example_file, index_label="probe_id", header=[saved["contoh"][0]["gsm"]], float_format="%.17g"
        )
        files.append((example_file, EXAMPLE_PATH))

        for name, part in (("pengembangan", train), ("uji_historis", test)):
            matrix_file = stage / f"{name}.tsv.gz"
            part.T.to_csv(
                matrix_file, sep="\t", index_label="probe_id", float_format="%.17g",
                compression={"method": "gzip", "compresslevel": 4, "mtime": 0},
            )
            metadata_file = stage / f"{name}_metadata.csv"
            samples.loc[part.index, ["gsm", "status"]].join(labels).join(folds).to_csv(metadata_file)
            files.extend([(matrix_file, SPLIT / matrix_file.name), (metadata_file, SPLIT / metadata_file.name)])

        for source, destination in files:
            destination.parent.mkdir(parents=True, exist_ok=True)
            source.replace(destination)

    print(f"Split: {len(train)} peserta pengembangan, {len(test)} peserta uji, {expression.shape[1]} probe.")
    print(f"Selisih skor maksimum terhadap notebook: {np.max(np.abs(prediction.scores - notebook_scores)):.2e}.")
    print(f"Dataset: {SPLIT}\nModel dan contoh: {ASSETS}")


if __name__ == "__main__":
    main()
