"""Free-cysteine counts handle design masks, padding, and single cysteines."""
# ruff: noqa: INP001, CPY001

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch.nn.functional import one_hot

from boltzgen.data import const
from boltzgen.task.analyze.analyze import Analyze

BACKBONE_ATOMS = 4


def _cys_features(
    path: Path,
    seq: str,
    design_mask: list[bool],
    sg_coords: list[list[float]],
    *,
    padded: bool = False,
) -> dict:
    types = [const.token_ids[const.prot_letter_to_token[aa]] for aa in seq]
    n_real = len(types)
    designed = list(design_mask)
    if padded:
        types += [const.token_ids["<pad>"], const.token_ids["<pad>"]]
        designed += [True, True]
    n = len(types)
    present = torch.arange(n) < n_real

    atom_to_token_rows = []
    rep_atom_indices = []
    backbone_flags = []
    coords = []
    atom_idx = 0
    cys_idx = 0
    sg_offset = const.ref_atoms["CYS"].index("SG")
    ca_offset = const.ref_atoms["CYS"].index("CA")
    for token_i, tid in enumerate(types):
        res_name = const.tokens[tid]
        n_atoms = (
            len(const.ref_atoms[res_name])
            if res_name in const.ref_atoms
            else BACKBONE_ATOMS
        )
        rep_atom_indices.append(atom_idx + ca_offset)
        for atom_offset in range(n_atoms):
            atom_to_token_rows.append(token_i)
            backbone_flags.append(
                bool(present[token_i]) and atom_offset < BACKBONE_ATOMS
            )
            if res_name == "CYS" and atom_offset == sg_offset and token_i < n_real:
                coords.append(sg_coords[cys_idx])
                cys_idx += 1
            else:
                coords.append([float(token_i * 10 + atom_offset), 0.0, 0.0])
        atom_idx += n_atoms

    atom_present = torch.tensor([bool(present[t]) for t in atom_to_token_rows])
    return {
        "id": path.stem,
        "path": path,
        "exception": False,
        "res_type": one_hot(torch.tensor(types), len(const.tokens)).float(),
        "asym_id": torch.zeros(n, dtype=torch.long),
        "mol_type": torch.full((n,), const.chain_type_ids["PROTEIN"], dtype=torch.long),
        "design_mask": torch.tensor(designed, dtype=torch.bool),
        "chain_design_mask": present.clone(),
        "token_pad_mask": present,
        "token_resolved_mask": present,
        "atom_resolved_mask": atom_present,
        "atom_pad_mask": atom_present,
        "atom_to_token": one_hot(torch.tensor(atom_to_token_rows), n).float(),
        "token_to_rep_atom": one_hot(torch.tensor(rep_atom_indices), atom_idx).bool(),
        "coords": torch.tensor(coords, dtype=torch.float32).unsqueeze(0),
        "backbone_mask": torch.tensor(backbone_flags, dtype=torch.bool),
        "binding_type": torch.zeros(n),
    }


@pytest.mark.parametrize(
    ("case", "expected"),
    [
        (("GGGGG", [True] * 5, [], True), 0),
        (("CGGGG", [False, True, True, True, True], [[0.0, 0.0, 0.0]], False), 0),
        (("GCGGG", [True] * 5, [[0.0, 0.0, 0.0]], False), 1),
        (("GCGCG", [True] * 5, [[0.0, 0.0, 0.0], [2.05, 0.0, 0.0]], False), 0),
        (("GCGCG", [True] * 5, [[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]], False), 2),
        (
            (
                "GCGCC",
                [True] * 5,
                [[0.0, 0.0, 0.0], [2.05, 0.0, 0.0], [10.0, 0.0, 0.0]],
                True,
            ),
            1,
        ),
    ],
    ids=[
        "no_cys_with_padding",
        "target_cys_excluded",
        "single_designed_cys",
        "bonded_pair",
        "unpaired_pair",
        "bonded_pair_plus_free_with_padding",
    ],
)
def test_free_cys_counts_unpaired_designed_cysteines(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    case: tuple[str, list[bool], list[list[float]], bool],
    expected: int,
) -> None:
    seq, design_mask, sg_coords, padded = case
    feat = _cys_features(
        tmp_path / "cys.cif",
        seq,
        design_mask,
        sg_coords,
        padded=padded,
    )
    data = SimpleNamespace(
        cfg=SimpleNamespace(target_id_regex=r"^(.*)$"),
        predict_set=SimpleNamespace(get_sample=lambda **_: feat),
    )
    monkeypatch.setattr(torch, "set_num_interop_threads", lambda _: None)
    task = Analyze(
        "test",
        data,
        design_dir=str(tmp_path),
        allatom_fold_metrics=False,
        compute_lddts=False,
        free_cys=True,
    )
    assert task.compute_metrics(sample_id=feat["id"]) == feat["id"]
    with np.load(task.metrics_dir / f"metrics_{feat['id']}.npz") as metrics:
        assert metrics["free_cysteines"].item() == expected
