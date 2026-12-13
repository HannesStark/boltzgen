from __future__ import annotations

import gzip
from pathlib import Path
from typing import TYPE_CHECKING, Optional, TextIO

import numpy as np

from boltzgen.data import const
from boltzgen.data.data import MSA, MSADeletion, MSAResidue, MSASequence

if TYPE_CHECKING:
    from redis import Redis


def _process_a3m(
    lines: TextIO,
    taxonomy: Optional[Redis] = None,
    max_seqs: Optional[int] = None,
) -> MSA:
    """Process an MSA file.

    Parameters
    ----------
    lines : TextIO
        The lines of the MsSA file.
    taxonomy : Redis
        The taxonomy database.
    max_seqs : int, optional
        The maximum number of sequences.

    Returns
    -------
    MSA
        The MSA object.

    """
    visited = set()
    sequences = []
    deletions = []
    residues = []
    expected_len: Optional[int] = None

    seq_idx = 0
    taxonomy_id = -1
    seq_chunks: list[str] = []

    def _flush_record() -> bool:
        nonlocal seq_idx, expected_len
        if not seq_chunks:
            return False
        seq_line = "".join(seq_chunks)
        seq_chunks.clear()

        # Process sequence first so aligned width is validated on every record
        # before deduplication strips gap characters.
        residue = []
        deletion = []
        count = 0
        res_idx = 0
        for c in seq_line:
            if c == ".":
                continue
            if c != "-" and c.islower():
                count += 1
                continue
            token = const.prot_letter_to_token.get(c, const.unk_token["PROTEIN"])
            token = const.token_ids[token]
            residue.append(token)
            if count > 0:
                deletion.append((res_idx, count))
                count = 0
            res_idx += 1

        if expected_len is None:
            expected_len = len(residue)
        elif len(residue) != expected_len:
            raise ValueError(
                f"A3M aligned sequence width mismatch at record {seq_idx}: "
                f"got {len(residue)} aligned columns, expected {expected_len}."
            )

        # Skip if duplicate sequence
        str_seq = seq_line.replace("-", "").replace(".", "").upper()
        if not str_seq or str_seq in visited:
            return False
        visited.add(str_seq)

        res_start = len(residues)
        res_end = res_start + len(residue)

        del_start = len(deletions)
        del_end = del_start + len(deletion)

        sequences.append((seq_idx, taxonomy_id, res_start, res_end, del_start, del_end))
        residues.extend(residue)
        deletions.extend(deletion)

        seq_idx += 1
        return (max_seqs is not None) and (seq_idx >= max_seqs)

    for line in lines:
        line: str
        line = line.strip()  # noqa: PLW2901
        if not line or line.startswith("#"):
            continue
        # Get taxonomy, if annotated
        if line.startswith(">"):
            if _flush_record():
                break
            header = line.split()[0]
            if taxonomy is None:
                taxonomy_id = -1
            elif header.startswith(">UniRef100"):
                uniref_id = header.split("_")[1]
                taxonomy_id = taxonomy.get(uniref_id)
                if taxonomy_id is None:
                    taxonomy_id = -1
            else:
                taxonomy_id = -1
            continue

        seq_chunks.append(line)

    if max_seqs is None or seq_idx < max_seqs:
        _flush_record()

    # Create MSA object
    msa = MSA(
        residues=np.array(residues, dtype=MSAResidue),
        deletions=np.array(deletions, dtype=MSADeletion),
        sequences=np.array(sequences, dtype=MSASequence),
    )
    return msa


def process_a3m(
    path: Path,
    taxonomy: Optional[Redis] = None,
    max_seqs: Optional[int] = None,
) -> MSA:
    """Process an A3M file.

    Parameters
    ----------
    path : Path
        The path to the a3m(.gz) file.
    taxonomy : Redis
        The taxonomy database.
    max_seqs : int, optional
        The maximum number of sequences.

    Returns
    -------
    MSA
        The MSA object.

    """
    # Read the file
    if path.suffix == ".gz":
        with gzip.open(str(path), "rt") as f:
            msa = _process_a3m(f, taxonomy, max_seqs)
    else:
        with path.open("r") as f:
            msa = _process_a3m(f, taxonomy, max_seqs)

    return msa
