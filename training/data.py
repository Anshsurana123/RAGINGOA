"""
Data loading and downloading utilities for MSMARCO-XI splits.
"""
import logging
from pathlib import Path
from typing import Any, Dict, Iterator, Optional
from huggingface_hub import hf_hub_download
import pyarrow.parquet as pq
import config

logger = logging.getLogger(__name__)

DATASET_REPO = "ai4bharat/MSMARCO-XI"


def download_split(language: str = "hin", split: str = "validation") -> Path:
    """
    Downloads (or locates in cache) the MSMARCO-XI parquet file for a given language split.
    """
    # Normalize language codes (e.g. hin -> hi, mar -> mr)
    lang_norm = {"hin": "hi", "mar": "mr", "ben": "bn", "tam": "ta", "tel": "te", "guj": "gu", "kan": "kn", "mal": "ml", "pan": "pa", "ori": "or", "urd": "ur", "nep": "ne", "san": "sa", "asm": "as", "eng": "en"}.get(language.lower(), language.lower())

    # 1. Check local directory in project
    for l in [lang_norm, language]:
        local_split_file = config.BASE_DIR / split / f"{l}{split[:3]}.parquet"
        if local_split_file.exists():
            return local_split_file

        local_raw_parquet = config.RAW_DATA_DIR / l / "raw_queries.parquet"
        if local_raw_parquet.exists():
            return local_raw_parquet

    lang_info = config.get_language_info(lang_norm)
    msmarco_prefix = lang_info.get("msmarco_file", language)

    # 2. Download from Hugging Face if not found locally
    subpath = f"{split}/{msmarco_prefix}{split[:3]}.parquet"
    logger.info(f"Resolving {subpath} from Hugging Face repo {DATASET_REPO}...")
    try:
        downloaded = hf_hub_download(
            repo_id=DATASET_REPO,
            filename=subpath,
            repo_type="dataset",
        )
        return Path(downloaded)
    except Exception as e:
        logger.warning(f"Failed to fetch {subpath}: {e}. Retrying without split folder prefix...")
        downloaded = hf_hub_download(
            repo_id=DATASET_REPO,
            filename=f"{msmarco_prefix}{split[:3]}.parquet",
            repo_type="dataset",
        )
        return Path(downloaded)


def iter_rows(path: Path, limit: Optional[int] = None) -> Iterator[Dict[str, Any]]:
    """
    Streams rows from a Parquet file efficiently using PyArrow batches.
    """
    pf = pq.ParquetFile(str(path))
    count = 0
    for batch in pf.iter_batches(batch_size=512):
        for row in batch.to_pylist():
            yield row
            count += 1
            if limit is not None and count >= limit:
                return
