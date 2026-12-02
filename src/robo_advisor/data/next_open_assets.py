"""Asset orders for the reviewed next-open research datasets."""

from robo_advisor.features.dataset import TEAM12_ASSETS

W2_HISTORICAL_ASSETS = (*TEAM12_ASSETS[:10], "KODEX_200")
W2_HISTORICAL_DATASETS = {
    "2008": "w2-11asset-2008-h10-next-open-price-only-v1",
    "2018": "w2-11asset-2018-h10-next-open-price-only-v1",
}
MIX_FOLD_DATASETS = {
    fold: f"w2-11asset-mix-{fold}-v1"
    for fold in ("2018-2019", "2020-2021", "2022-2023", "2025-replay")
}
DOMESTIC_NEXT_OPEN_ASSETS = frozenset({"KODEX_200TR", "KTB10Y", "KODEX_200"})


def next_open_assets(dataset_id):
    if dataset_id in W2_HISTORICAL_DATASETS.values() or dataset_id in MIX_FOLD_DATASETS.values():
        return W2_HISTORICAL_ASSETS
    return TEAM12_ASSETS
