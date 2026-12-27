"""Check atom14 marker handling through the public mmCIF output."""
# ruff: noqa: INP001

import gemmi
import numpy as np
import pytest
import torch
from torch.nn.functional import one_hot

from boltzgen.data import const
from boltzgen.data.data import Bond, Structure, convert_atom_name, convert_ccd
from boltzgen.data.feature.featurizer import res_from_atom14
from boltzgen.data.write.mmcif import to_mmcif


@pytest.mark.parametrize(
    ("offset", "first_count"), [(0.0, 4), (0.125, 4), (0.5, 4), (1.5, 5)]
)
def test_atom14_fallback_hides_only_markers(offset: float, first_count: int) -> None:
    # Both rows decode to UNK. The first has an invalid signature. The second
    # has a distinct CB and the nine markers of a recognized UNK.
    backbone = torch.tensor([[0, 0, 0], [1, 0, 0], [1, 1, 0], [1, 2, 0.0]])
    coords = torch.zeros(2, 14, 3)
    coords[:, :4] = backbone
    coords[0, 4:] = backbone[1]
    coords[0, 4, 2] = offset
    coords[1, 4] = torch.tensor([1, 0, 1.5])
    coords[1, 5:] = backbone[0]
    names = ["N", "CA", "C", "O", "CB", *(f"FL{i}" for i in range(5, 14))]
    features = {
        "id": "atom14",
        "entity_id": torch.zeros(2, dtype=torch.long),
        "asym_id": torch.zeros(2, dtype=torch.long),
        "sym_id": torch.zeros(2, dtype=torch.long),
        "mol_type": torch.full((2,), const.chain_type_ids["PROTEIN"]),
        "token_index": torch.arange(2),
        "token_to_res": torch.arange(2),
        "residue_index": torch.arange(2),
        "is_standard": torch.ones(2, dtype=torch.bool),
        "design_mask": torch.ones(2, dtype=torch.bool),
        "ccd": torch.tensor([convert_ccd("UNK")] * 2),
        "res_type": one_hot(
            torch.full((2,), const.token_ids["UNK"]), len(const.tokens)
        ),
        "coords": coords.flatten(0, 1),
        "atom_to_token": torch.eye(2).repeat_interleave(14, dim=0),
        "atom_resolved_mask": torch.ones(28, dtype=torch.bool),
        "atom_pad_mask": torch.ones(28, dtype=torch.bool),
        "new_to_old_atomidx": torch.arange(28),
        "type_bonds": torch.zeros(2, 2, dtype=torch.long),
        "structure_bonds": np.array([], dtype=Bond),
        "ref_atom_name_chars": one_hot(
            torch.tensor([convert_atom_name(name) for name in names] * 2), 64
        ),
        "ref_charge": torch.zeros(28),
        "ref_element": torch.zeros(28, const.num_elements, dtype=torch.long),
    }
    structure, _, _ = Structure.from_feat(res_from_atom14(features))
    block = gemmi.cif.read_string(to_mmcif(structure)).sole_block()
    sites = block.find(
        "_atom_site.",
        ["label_seq_id", "label_comp_id", "label_atom_id", "Cartn_z", "occupancy"],
    )
    assert [(seq, res, name) for seq, res, name, *_ in sites] == [
        (seq, "UNK", name)
        for seq, count in (("1", first_count), ("2", 5))
        for name in names[:count]
    ]
    assert (float(sites[-1][3]), float(sites[-1][4])) == (1.5, 1.0)
    debug = gemmi.cif.read_string(
        to_mmcif(structure, write_fake_atoms=True)
    ).sole_block()
    np.testing.assert_allclose(
        np.array(
            [list(debug.find_values(f"_atom_site.Cartn_{axis}")) for axis in "xyz"],
            dtype=float,
        ).T,
        coords.flatten(0, 1).numpy(),
    )
