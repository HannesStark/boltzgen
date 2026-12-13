import functools
import json
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path
import re
import string
from typing import Dict, List, Optional, Tuple, Union
import numpy.typing as npt
import numpy as np
import biotite
from mashumaro.mixins.dict import DataClassDictMixin

from rdkit.Chem import Mol
import torch

from boltzgen.data import const

####################################################################################################
# SERIALIZABLE
####################################################################################################


class NumpySerializable:
    """Serializable datatype."""

    @classmethod
    def load(cls: "NumpySerializable", path: Path) -> "NumpySerializable":
        """Load the object from an NPZ file.

        Parameters
        ----------
        path : Path
            The path to the file.

        Returns
        -------
        Serializable
            The loaded object.

        """
        with np.load(path) as data:
            return cls(**{k: data[k] for k in data.files})

    def dump(self, path: Path) -> None:
        """Dump the object to an NPZ file.

        Parameters
        ----------
        path : Path
            The path to the file.

        """
        np.savez_compressed(str(path), **asdict(self))


class JSONSerializable(DataClassDictMixin):
    """Serializable datatype."""

    @classmethod
    def load(cls: "JSONSerializable", path: Path) -> "JSONSerializable":
        """Load the object from a JSON file.

        Parameters
        ----------
        path : Path
            The path to the file.

        Returns
        -------
        Serializable
            The loaded object.

        """
        with path.open("r") as f:
            return cls.from_dict(json.load(f))

    def dump(self, path: Path) -> None:
        """Dump the object to a JSON file.

        Parameters
        ----------
        path : Path
            The path to the file.

        """
        with path.open("w") as f:
            json.dump(self.to_dict(), f)


####################################################################################################
# SOURCE
####################################################################################################


@dataclass(frozen=True, slots=True)
class PDB:
    """A raw MMCIF PDB file."""

    id: str
    path: str


@dataclass(frozen=True, slots=True)
class A3M:
    """A raw A3M MSA file."""

    id: str
    path: str


@dataclass(frozen=True, slots=True)
class HHR:
    """A raw HRR Template file."""

    id: str
    path: str


@dataclass(frozen=True, slots=True)
class PFAM:
    """A raw PFAM Template file."""

    entity_id: str
    seq_id: str


@dataclass(frozen=True, slots=True)
class PFamSet:
    """A set of raw PFAM Template files."""

    pdb_id: str
    entities: list[PFAM]


@dataclass(frozen=True, slots=True)
class PubChem:
    """A raw PubChem file."""

    id: str
    aid: int
    sid: int
    cid: int
    outcome: int
    activity_name: str
    activity_qualifier: str
    affinity: float
    normalized_protein_accession: str
    protein_cluster: str
    modify_date: str
    deposit_date: str
    pair_id: int
    assay_prot_id: int
    smiles: List[str]
    mols: List[Mol] = None
    protein_cluster_03: Optional[str] = None
    protein_cluster_06: Optional[str] = None
    protein_cluster_09: Optional[str] = None
    protein_sequences: List[str] = None


@dataclass(frozen=True, slots=True)
class MDData:
    """A raw MD file."""

    pdb_id: str
    id: str
    path: str


@dataclass(frozen=True, slots=True)
class UniProtData:
    """A raw Uniprot file."""

    pdb_ids: List[str]
    id: str
    uniprot_id: str
    path: str
    ref_seq: str


####################################################################################################
# HELPERS
####################################################################################################


def convert_ccd(name: str) -> Tuple[int, int, int, int, int]:
    """Convert a ccd code to a standard format.

    Parameters
    ----------
    name : str
        The atom name.

    Returns
    -------
    Tuple[int, int, int, int]
        The converted atom name.

    """
    name = name.strip().upper()
    name = [ord(c) - 32 for c in name]
    name = name + [0] * (5 - len(name))
    return tuple(name)


def convert_atom_name(name: str) -> Tuple[int, int, int, int]:
    """Convert an atom name to a standard format.

    Parameters
    ----------
    name : str
        The atom name.

    Returns
    -------
    Tuple[int, int, int, int]
        The converted atom name.

    """

    name = name.strip().upper()
    name = [ord(c) - 32 for c in name]
    name = name + [0] * (4 - len(name))
    return tuple(name)


_FAKE_OR_MASK_ATOM_RE = re.compile(
    rf"(?:{re.escape(const.fake_element.upper())}|{re.escape(const.mask_element.upper())})\d+"
)
_SMILES_LIG_RES_RE = re.compile(r"LIG\d+")


def is_fake_or_mask_atom_name(atom_name: str, mol_type: int) -> bool:
    """Return True for synthetic fake/mask atoms on polymer residues."""
    return (
        mol_type != const.chain_type_ids["NONPOLYMER"]
        and _FAKE_OR_MASK_ATOM_RE.fullmatch(atom_name.upper()) is not None
    )


def _iter_chain_id_candidates():
    """Yield unique chain IDs: Z..A, 9..0, AA..ZZ, AAA..ZZZ."""
    yield from reversed(string.ascii_uppercase)
    yield from reversed(string.digits)
    for a in string.ascii_uppercase:
        for b in string.ascii_uppercase:
            yield a + b
    for a in string.ascii_uppercase:
        for b in string.ascii_uppercase:
            for c in string.ascii_uppercase:
                yield a + b + c


def map_chain_names_unique(
    chains, *, strip_digits: bool = True, first_char_only: bool = False
) -> list[str]:
    """Map chains positionally to unique output chain IDs (supporting duplicate raw names and >702 chains)."""

    def _base_name(raw: str) -> str:
        if first_char_only:
            return raw[0] if raw else ""
        return re.sub(r"\d+", "", raw) if strip_digits else raw

    raw_ids = [
        c["name"].item() if hasattr(c["name"], "item") else str(c["name"])
        for c in chains
    ]
    preferred = [_base_name(raw) for raw in raw_ids]
    preferred_set = set(preferred)
    used: set[str] = set()
    mapped: list[str] = []
    candidates = _iter_chain_id_candidates()
    for base in preferred:
        new_id = base
        if not new_id or new_id in used:
            for candidate in candidates:
                if candidate not in preferred_set and candidate not in used:
                    new_id = candidate
                    break
            else:
                raise ValueError("Exceeded maximum number of unique chain IDs.")
        mapped.append(new_id)
        used.add(new_id)
    return mapped


@functools.lru_cache(maxsize=4096)
def elem_from_name(atom_name, res_name):
    atom_key = re.sub(r"\d", "", atom_name).upper()
    if (
        _SMILES_LIG_RES_RE.fullmatch(str(res_name)) is not None
        and atom_key in const.element_to_atomic_num
    ):
        return atom_key
    if atom_key in const.ambiguous_atoms:
        if isinstance(const.ambiguous_atoms[atom_key], str):
            element = const.ambiguous_atoms[atom_key]
        elif res_name in const.ambiguous_atoms[atom_key]:
            element = const.ambiguous_atoms[atom_key][res_name]
        else:
            element = const.ambiguous_atoms[atom_key]["*"]
    else:
        element = atom_key[0]
    return element


def numeric_to_string(
    name: Union[Tuple[int, int, int, int], Tuple[int, int, int, int, int]],
) -> str:
    name = [chr(c + 32) for c in name if c != 0]
    name = "".join(name)
    return name


####################################################################################################
# STRUCTURE
####################################################################################################


Atom = [
    ("name", np.dtype("<U4")),
    ("coords", np.dtype("3f4")),  # first conformer will be duplicated in this field
    ("is_present", np.dtype("?")),
    ("bfactor", np.dtype("f4")),
    ("plddt", np.dtype("f4")),
]


Bond = [
    ("chain_1", np.dtype("i4")),
    ("chain_2", np.dtype("i4")),
    ("res_1", np.dtype("i4")),
    ("res_2", np.dtype("i4")),
    ("atom_1", np.dtype("i4")),
    ("atom_2", np.dtype("i4")),
    ("type", np.dtype("i1")),
]

Residue = [
    ("name", np.dtype("<U5")),
    ("res_type", np.dtype("i1")),
    ("res_idx", np.dtype("i4")),
    ("atom_idx", np.dtype("i4")),
    ("atom_num", np.dtype("i4")),
    ("atom_center", np.dtype("i4")),
    ("atom_disto", np.dtype("i4")),
    ("is_standard", np.dtype("?")),
    ("is_present", np.dtype("?")),
]

Chain = [
    ("name", np.dtype("<U5")),
    ("mol_type", np.dtype("i1")),
    ("entity_id", np.dtype("i4")),
    ("sym_id", np.dtype("i4")),
    ("asym_id", np.dtype("i4")),
    ("atom_idx", np.dtype("i4")),
    ("atom_num", np.dtype("i4")),
    ("res_idx", np.dtype("i4")),
    ("res_num", np.dtype("i4")),
    ("cyclic_period", np.dtype("i4")),
    ("symmetric_group", np.dtype("i4")),
]

Interface = [
    ("chain_1", np.dtype("i4")),
    ("chain_2", np.dtype("i4")),
]

Coords = [
    ("coords", np.dtype("3f4")),
]

# This is completely superfluos and ideally would be removed out of the repository
Ensemble = [
    ("atom_coord_idx", np.dtype("i4")),
    ("atom_num", np.dtype("i4")),
]


def _unique_chain_index(chains: np.ndarray, chain_name: str) -> int:
    """Resolve a chain name to a scalar index without choosing an arbitrary match."""
    indices = np.where(chains["name"] == chain_name)[0]
    if indices.size != 1:
        msg = (
            f"Chain name {chain_name!r} matched {indices.size} chains; "
            "expected exactly one."
        )
        raise ValueError(msg)
    return indices.item()


def _insert_coordinate_models(
    coords: np.ndarray,
    ensemble: np.ndarray,
    atom_idx: int,
    insert_coords: np.ndarray,
    insert_ensemble: np.ndarray,
) -> np.ndarray:
    """Insert one shared conformer or corresponding conformers into each model."""
    target_models = ensemble if len(ensemble) else [(0, len(coords))]
    donor_models = (
        insert_ensemble if len(insert_ensemble) else [(0, len(insert_coords))]
    )
    if len(donor_models) not in (1, len(target_models)):
        raise ValueError(
            "Inserted coordinates must have one conformer or the same number "
            "of conformers as the target."
        )
    result = []
    for i, (start, count) in enumerate(target_models):
        donor_start, donor_count = donor_models[i if len(donor_models) > 1 else 0]
        result.append(
            np.insert(
                coords[start : start + count],
                atom_idx,
                insert_coords[donor_start : donor_start + donor_count],
            )
        )
    return np.concatenate(result)


def _update_backbone_cyclization(
    before: "Structure", after: "Structure", chain_idx: int
) -> None:
    """Keep an existing N/C closure on the edited chain's actual termini."""
    old_chain = before.chains[chain_idx]
    # Feature reconstruction can retain the closure while resetting its period.
    if old_chain["res_num"] == 0 or len(before.bonds) == 0:
        return
    new_chain = after.chains[chain_idx]
    old_first = old_chain["res_idx"]
    old_last = old_first + old_chain["res_num"] - 1
    # Bond chain fields index the chain table, independently of asym_id.
    same_chain = (before.bonds["chain_1"] == chain_idx) & (
        before.bonds["chain_2"] == chain_idx
    )
    for n_end, c_end in ((1, 2), (2, 1)):
        matches = np.flatnonzero(
            same_chain
            & (before.bonds[f"res_{n_end}"] == old_first)
            & (before.bonds[f"res_{c_end}"] == old_last)
            & (before.atoms["name"][before.bonds[f"atom_{n_end}"]] == "N")
            & (before.atoms["name"][before.bonds[f"atom_{c_end}"]] == "C")
        )
        for bond_idx in matches:
            for end, res_idx, name in (
                (n_end, new_chain["res_idx"], "N"),
                (c_end, new_chain["res_idx"] + new_chain["res_num"] - 1, "C"),
            ):
                residue = after.residues[res_idx]
                atoms = after.atoms[
                    residue["atom_idx"] : residue["atom_idx"] + residue["atom_num"]
                ]
                atom_offset = np.flatnonzero(atoms["name"] == name).item()
                after.bonds[bond_idx][f"res_{end}"] = res_idx
                after.bonds[bond_idx][f"atom_{end}"] = residue["atom_idx"] + atom_offset
            after.chains[chain_idx]["cyclic_period"] = new_chain["res_num"]
    # Other terminal connections can also carry a cyclic flag. Their original
    # endpoints keep the ordinary remapping; they are not backbone closures.


@dataclass(frozen=True, slots=True)
class Structure(NumpySerializable):
    """Structure datatype."""

    atoms: np.ndarray
    bonds: np.ndarray
    residues: np.ndarray
    chains: np.ndarray
    interfaces: np.ndarray
    mask: np.ndarray
    coords: np.ndarray
    ensemble: np.ndarray

    @classmethod
    def load(cls: "Structure", path: Path) -> "Structure":
        """Load a structure from an NPZ file.

        Parameters
        ----------
        path : Path
            The path to the file.

        Returns
        -------
        Structure
            The loaded structure.

        """
        with np.load(path) as structure:
            # Temporary for adding a cyclic period that is not yet in the preprocessed data
            if "cyclic_period" not in structure["chains"].dtype.names:
                chains = np.empty(structure["chains"].shape, dtype=Chain)
                for name in structure["chains"].dtype.names:
                    chains[name] = structure["chains"][name]
                chains["cyclic_period"] = -1
            else:
                chains = structure["chains"]

            return cls(
                atoms=structure["atoms"],
                bonds=structure["bonds"],
                residues=structure["residues"],
                chains=chains,
                interfaces=structure["interfaces"],
                mask=structure["mask"],
                coords=structure["coords"],
                ensemble=structure["ensemble"],
            )

    @classmethod
    def concatenate(
        self, str_1: "Structure", str_2: "Structure", return_renaming: bool = False
    ) -> "Structure":
        """Concatenate two structures
        Parameters
        ----------
        str_1 : Structure

        str_2 : Structure
        """
        if len(str_1.chains) == 0:
            return (str_2, {}) if return_renaming else str_2
        elif len(str_2.chains) == 0:
            return (str_1, {}) if return_renaming else str_1

        # get size protein
        num_atoms1 = str_1.atoms.shape[0]
        num_atoms2 = str_2.atoms.shape[0]
        num_res1 = str_1.residues.shape[0]
        num_chains1 = str_1.chains.shape[0]

        # Build new atoms
        atoms = np.concatenate([str_1.atoms.copy(), str_2.atoms.copy()])

        # Build new residues
        residues_1 = str_1.residues.copy()
        residues_2 = str_2.residues.copy()
        residues_2["atom_idx"] = residues_2["atom_idx"] + num_atoms1
        residues_2["atom_center"] = residues_2["atom_center"] + num_atoms1
        residues_2["atom_disto"] = residues_2["atom_disto"] + num_atoms1
        residues = np.concatenate([residues_1, residues_2])

        # Build new chains
        chains_1 = str_1.chains.copy()
        chains_2 = str_2.chains.copy()
        chains_2["atom_idx"] = chains_2["atom_idx"] + num_atoms1

        def _chain_seq_key(struct: "Structure", chain) -> tuple:
            mol_type = int(chain["mol_type"])
            res_slice = struct.residues["name"][
                chain["res_idx"] : chain["res_idx"] + chain["res_num"]
            ]
            return (mol_type, tuple(res_slice.tolist()))

        str_1_key_to_entity: dict[tuple, int] = {}
        entity_next_sym: dict[int, int] = {}
        for chain_1 in chains_1:
            key = _chain_seq_key(str_1, chain_1)
            ent = int(chain_1["entity_id"])
            str_1_key_to_entity.setdefault(key, ent)
            entity_next_sym[ent] = max(
                entity_next_sym.get(ent, 0), int(chain_1["sym_id"]) + 1
            )

        next_new_entity_id = (
            int(chains_1["entity_id"].max()) + 1 if len(chains_1) > 0 else 0
        )
        old_ent2_to_new: dict[int, int] = {}
        for chain_idx, chain_2 in enumerate(chains_2):
            key = _chain_seq_key(str_2, chain_2)
            if key in str_1_key_to_entity:
                new_ent = str_1_key_to_entity[key]
                chains_2["entity_id"][chain_idx] = new_ent
                chains_2["sym_id"][chain_idx] = entity_next_sym.get(new_ent, 0)
                entity_next_sym[new_ent] = int(chains_2["sym_id"][chain_idx]) + 1
            else:
                old_ent = int(chain_2["entity_id"])
                if old_ent not in old_ent2_to_new:
                    old_ent2_to_new[old_ent] = next_new_entity_id
                    next_new_entity_id += 1
                new_ent = old_ent2_to_new[old_ent]
                chains_2["entity_id"][chain_idx] = new_ent
                chains_2["sym_id"][chain_idx] = entity_next_sym.get(new_ent, 0)
                entity_next_sym[new_ent] = int(chains_2["sym_id"][chain_idx]) + 1
        chains_2["res_idx"] = (
            chains_2["res_idx"]
            + chains_1["res_idx"][-1]
            + chains_1["res_num"][-1]
            - chains_2["res_idx"][0]
        )
        chains_2["asym_id"] = (
            chains_2["asym_id"] + chains_1["asym_id"][-1] + 1 - chains_2["asym_id"][0]
        )
        chains = np.concatenate([chains_1, chains_2])

        # Find names for new chains (single uppercase letters, then 2-letter tags past 26 chains)
        names1 = chains_1["name"]
        names2 = chains_2["name"]
        all_letters = list(string.ascii_uppercase) + [
            a + b for a in string.ascii_uppercase for b in string.ascii_uppercase
        ]
        used_letters = set(names1.tolist()) | set(names2.tolist())
        replacement_iter = (ch for ch in all_letters if ch not in used_letters)
        replacements = {}
        new_names2 = []
        names1_set = set(names1.tolist())
        for ch in names2:
            ch_str = ch.item()
            if ch_str in names1_set:
                new_ch = next(replacement_iter)
                used_letters.add(new_ch)
                replacements[ch_str] = new_ch
                new_names2.append(new_ch)
            else:
                new_names2.append(ch_str)
        new_names2 = np.array(new_names2, dtype=chains["name"].dtype)
        chains["name"] = np.concatenate([names1, new_names2])

        # Build new bonds
        bonds_1 = str_1.bonds.copy()
        bonds_2 = np.array(
            [
                (
                    num_chains1 + chain_1,
                    num_chains1 + chain_2,
                    num_res1 + res_1,
                    num_res1 + res_2,
                    atom_1 + num_atoms1,
                    atom_2 + num_atoms1,
                    type,
                )
                for chain_1, chain_2, res_1, res_2, atom_1, atom_2, type in str_2.bonds  # noqa: A001
            ],
            dtype=Bond,
        )
        bonds = np.concatenate([bonds_1, bonds_2])

        # Build new mask
        mask = np.concatenate([str_1.mask.copy(), str_2.mask.copy()])

        # Build new ensemble and coords, preserving per-model blocks when both
        # structures have matching multi-model ensembles.
        if num_atoms1 == 0:
            ensemble = str_2.ensemble.copy()
            ensemble["atom_num"] = atoms.shape[0]
            coords = str_2.coords.copy()
        elif num_atoms2 == 0:
            ensemble = str_1.ensemble.copy()
            ensemble["atom_num"] = atoms.shape[0]
            coords = str_1.coords.copy()
        elif len(str_1.ensemble) > 1 and len(str_1.ensemble) == len(str_2.ensemble):
            total_atoms = atoms.shape[0]
            coord_blocks = []
            ensemble_rows = []
            for m, (e1, e2) in enumerate(zip(str_1.ensemble, str_2.ensemble)):
                c1 = str_1.coords[
                    int(e1["atom_coord_idx"]) : int(e1["atom_coord_idx"]) + int(e1["atom_num"])
                ]
                c2 = str_2.coords[
                    int(e2["atom_coord_idx"]) : int(e2["atom_coord_idx"]) + int(e2["atom_num"])
                ]
                coord_blocks.append(c1)
                coord_blocks.append(c2)
                ensemble_rows.append((m * total_atoms, total_atoms))
            coords = np.concatenate(coord_blocks)
            ensemble = np.array(ensemble_rows, dtype=Ensemble)
        else:
            ensemble = np.array([(0, atoms.shape[0])], dtype=Ensemble)
            e1 = str_1.ensemble[0]
            e2 = str_2.ensemble[0]
            c1 = str_1.coords[
                int(e1["atom_coord_idx"]) : int(e1["atom_coord_idx"]) + int(e1["atom_num"])
            ]
            c2 = str_2.coords[
                int(e2["atom_coord_idx"]) : int(e2["atom_coord_idx"]) + int(e2["atom_num"])
            ]
            coords = np.concatenate([c1.copy(), c2.copy()])

        # Interfaces
        interfaces_1 = str_1.interfaces.copy()
        interfaces_2 = str_2.interfaces.copy()
        interfaces_2["chain_1"] = interfaces_2["chain_1"] + num_chains1
        interfaces_2["chain_2"] = interfaces_2["chain_2"] + num_chains1
        interfaces = np.concatenate([interfaces_1, interfaces_2])

        data = self(
            atoms=atoms,
            bonds=bonds,
            residues=residues,
            chains=chains,
            interfaces=interfaces,
            mask=mask,
            coords=coords,
            ensemble=ensemble,
        )

        if return_renaming:
            return data, replacements
        return data

    @classmethod
    def insert(
        self, structure: "Structure", chain_name: str, res_idx: int, num_residues: int
    ) -> "Structure":
        """Insert number of residues into chain of a strucure object.
        This creates new residues and inserts them into the structure.residues at the index obtained from the specified chain and the res_idx that indexes the chain.
        The inserted residues are GLY and the corresponding atoms are inserted into the structure.atoms.
        The bonds are correctly reindexed.
        The residue and atom indices in the chains are also appropriately reindexed.
        The mask remains the same, and the inserted coords are 000 for the inserted atoms.

        Parameters
        ----------
        structure : Structure
            Structure in which to insert the residues.

        chain_name : str
            Name of the chain in which the residues should be inserted.

        res_idx : int
            Residue index (starts at 0 for the chain) for where the residue should be inserted in the chain.

        num_residues : int
            Number of residues that are inserted at the res_idx

        """
        # -1. Define Glycine properties using the const module
        gly_atom_names = const.ref_atoms["GLY"]
        num_atoms_per_gly = len(gly_atom_names)
        num_new_atoms = num_residues * num_atoms_per_gly

        # Make copies of the original data to avoid in-place modification
        atoms = structure.atoms.copy()
        residues = structure.residues.copy()
        chains = structure.chains.copy()
        bonds = structure.bonds.copy()
        coords = structure.coords.copy()
        ensemble = structure.ensemble.copy()

        target_chain_idx = _unique_chain_index(chains, chain_name)
        # Scalar records are views: retain the original values as chains change.
        target_chain = chains[target_chain_idx].copy()
        if not 0 <= res_idx <= int(target_chain["res_num"]):
            msg = (
                f"Insertion position {res_idx} outside chain {chain_name!r}: "
                f"expected 0 <= position <= {target_chain['res_num']}."
            )
            raise ValueError(msg)

        # Absolute residue index in the full `residues` array
        res_insert_idx = int(target_chain["res_idx"]) + res_idx

        # Absolute atom index in the full `atoms` array
        if res_idx == target_chain["res_num"]:
            # Inserting at the very end of the chain
            atom_insert_idx = target_chain["atom_idx"] + target_chain["atom_num"]
            next_res_idx = (
                int(residues["res_idx"][res_insert_idx - 1]) + 1
                if target_chain["res_num"]
                else 0
            )
        else:
            # Inserting before an existing residue
            atom_insert_idx = residues[res_insert_idx]["atom_idx"]
            next_res_idx = int(residues["res_idx"][res_insert_idx])
        atom_insert_idx = atom_insert_idx.item()

        # Create new atoms and residues to be inserted
        insert_atoms_list = []
        insert_residues_list = []
        atom_creation_idx = atom_insert_idx
        for i in range(num_residues):
            # Create the new residue tuple
            insert_residues_list.append(
                (
                    "GLY",  # name
                    const.token_ids["GLY"],  # res_type
                    next_res_idx + i,  # retain existing offsets and gaps
                    atom_creation_idx,  # atom_idx (absolute)
                    num_atoms_per_gly,  # atom_num
                    atom_creation_idx
                    + const.res_to_center_atom_id["GLY"],  # atom_center
                    atom_creation_idx + const.res_to_disto_atom_id["GLY"],  # atom_disto
                    True,  # is_standard
                    True,  # is_present
                )
            )

            # Create the new atom tuples for this residue
            for atom_name in gly_atom_names:
                insert_atoms_list.append(
                    (
                        atom_name,
                        [0.0, 0.0, 0.0],
                        True,  # is_present
                        0.0,  # bfactor
                        0.0,  # plddt
                    )
                )
            atom_creation_idx += num_atoms_per_gly
        insert_atoms = np.array(insert_atoms_list, dtype=Atom)
        insert_residues = np.array(insert_residues_list, dtype=Residue)
        insert_coords = np.array(
            [(np.zeros(3, dtype=np.float32),) for _ in range(num_new_atoms)],
            dtype=Coords,
        )

        # Insert new data into main arrays
        final_atoms = np.insert(atoms, atom_insert_idx, insert_atoms)
        final_residues = np.insert(residues, res_insert_idx, insert_residues)
        final_coords = _insert_coordinate_models(
            coords,
            ensemble,
            atom_insert_idx,
            insert_coords,
            np.array([], dtype=Ensemble),
        )

        # Update indices in all data structures

        # Update residues: Shift atom indices for all residues that now come after the new ones.
        residues_after_mask = np.arange(
            res_insert_idx + num_residues, len(final_residues)
        )
        if residues_after_mask.size > 0:
            final_residues["atom_idx"][residues_after_mask] += num_new_atoms
            final_residues["atom_center"][residues_after_mask] += num_new_atoms
            final_residues["atom_disto"][residues_after_mask] += num_new_atoms
        # Update res_idx for residues within the same chain that now come after the new ones.
        chain_res_start_orig = target_chain["res_idx"]
        chain_res_end_orig = chain_res_start_orig + target_chain["res_num"]
        in_chain_after_mask = np.arange(
            res_insert_idx + num_residues, chain_res_end_orig + num_residues
        )
        if in_chain_after_mask.size > 0:
            final_residues["res_idx"][in_chain_after_mask] += num_residues

        # Update chains: Update counts for the target chain and indices for all subsequent chains.
        chains["res_num"][target_chain_idx] += num_residues
        chains["atom_num"][target_chain_idx] += num_new_atoms
        chains_after_mask = np.arange(target_chain_idx + 1, len(chains))
        if chains_after_mask.size > 0:
            chains["res_idx"][chains_after_mask] += num_residues
            chains["atom_idx"][chains_after_mask] += num_new_atoms

        # Update bonds: Shift atom and residue indices for any bond affected by the insertion.
        if bonds.size > 0:
            bonds["atom_1"][bonds["atom_1"] >= atom_insert_idx] += num_new_atoms
            bonds["atom_2"][bonds["atom_2"] >= atom_insert_idx] += num_new_atoms
            bonds["res_1"][bonds["res_1"] >= res_insert_idx] += num_residues
            bonds["res_2"][bonds["res_2"] >= res_insert_idx] += num_residues
            # Bond chain indices do not change as we are not adding/removing chains.

        # Update ensemble: Reflect the new total number of atoms.
        if ensemble.size > 0:
            ensemble["atom_num"] += num_new_atoms
            # If there are multiple ensemble entries, update all of them.
            for i in range(1, len(ensemble)):
                ensemble[i]["atom_coord_idx"] = (
                    ensemble[i - 1]["atom_coord_idx"] + ensemble[i - 1]["atom_num"]
                )

        # Create and return the new Structure object
        result = Structure(
            atoms=final_atoms,
            bonds=bonds,
            residues=final_residues,
            chains=chains,
            interfaces=structure.interfaces.copy(),
            mask=structure.mask.copy(),
            coords=final_coords,
            ensemble=ensemble,
        )
        _update_backbone_cyclization(structure, result, target_chain_idx)
        return result

    @classmethod
    def fuse(
        self,
        structure1: "Structure",
        structure2: "Structure",
        chain_name: str,
        res_reindex: bool = False,
    ) -> "Structure":
        """Fuses one structure to a chain in the first structure
        Parameters
        ---------
        structure1: Structure
            Structure where we fuse
        structure2: Structure
            Structure where we take the chain from, needs to be a single chain
            with one conformer (broadcast to all target conformers) or the same
            number of conformers as structure1 (paired by position).
        chain_id: chain id of there chain where we wish to
        """
        assert len(structure2.chains) == 1

        # Make copies of the original data to avoid in-place modification
        atoms = structure1.atoms.copy()
        residues = structure1.residues.copy()
        chains = structure1.chains.copy()
        bonds = structure1.bonds.copy()
        coords = structure1.coords.copy()
        ensemble = structure1.ensemble.copy()
        num_new_atoms = len(structure2.atoms)
        num_new_residues = len(structure2.residues)

        target_chain_idx = _unique_chain_index(chains, chain_name)
        # Preserve the target entity and residue counts while updating chains.
        target_chain = chains[target_chain_idx].copy()

        for idx in range(len(chains)):
            if chains["entity_id"][idx] >= target_chain["entity_id"]:
                chains["entity_id"][idx] += 1
        chains["entity_id"][target_chain_idx] = structure1.chains["entity_id"][
            target_chain_idx
        ]

        # Absolute residue index in the full `residues` array
        res_insert_idx = int(target_chain["res_idx"]) + int(target_chain["res_num"])

        atom_insert_idx = int(target_chain["atom_idx"]) + int(target_chain["atom_num"])

        insert_atoms = structure2.atoms.copy()
        insert_residues = structure2.residues.copy()
        insert_coords = structure2.coords.copy()
        res_index_offset = 0
        if res_reindex and num_new_residues:
            # Crops can retain leading offsets and internal residue-index gaps.
            # Append after the last retained index, rather than the residue count.
            last_res_idx = (
                residues["res_idx"][res_insert_idx - 1]
                if target_chain["res_num"]
                else -1
            )
            res_index_offset = int(last_res_idx) + 1 - int(insert_residues["res_idx"][0])
        for residue in insert_residues:
            if res_reindex:
                residue["res_idx"] += res_index_offset
            residue["atom_idx"] += atom_insert_idx
            residue["atom_center"] += atom_insert_idx
            residue["atom_disto"] += atom_insert_idx

        final_atoms = np.insert(atoms, atom_insert_idx, insert_atoms)
        final_residues = np.insert(residues, res_insert_idx, insert_residues)
        final_coords = _insert_coordinate_models(
            coords, ensemble, atom_insert_idx, insert_coords, structure2.ensemble
        )

        # Update indices in all data structures
        chains["res_num"][target_chain_idx] += num_new_residues
        chains["atom_num"][target_chain_idx] += num_new_atoms
        residues_after_mask = np.arange(
            res_insert_idx + len(insert_residues), len(final_residues)
        )
        if residues_after_mask.size > 0:
            final_residues["atom_idx"][residues_after_mask] += len(insert_atoms)
            final_residues["atom_center"][residues_after_mask] += len(insert_atoms)
            final_residues["atom_disto"][residues_after_mask] += len(insert_atoms)

        chains_after_mask = np.arange(target_chain_idx + 1, len(chains))
        if chains_after_mask.size > 0:
            chains["res_idx"][chains_after_mask] += num_new_residues
            chains["atom_idx"][chains_after_mask] += num_new_atoms

        # Update bonds: Shift atom and residue indices for any bond affected by the insertion.
        if bonds.size > 0:
            bonds["atom_1"][bonds["atom_1"] >= atom_insert_idx] += num_new_atoms
            bonds["atom_2"][bonds["atom_2"] >= atom_insert_idx] += num_new_atoms
            bonds["res_1"][bonds["res_1"] >= res_insert_idx] += num_new_residues
            bonds["res_2"][bonds["res_2"] >= res_insert_idx] += num_new_residues

        # Donor bonds retain their chemistry and move into the target chain.
        insert_bonds = structure2.bonds.copy()
        for end in (1, 2):
            insert_bonds[f"chain_{end}"] = target_chain_idx
            insert_bonds[f"res_{end}"] += res_insert_idx
            insert_bonds[f"atom_{end}"] += atom_insert_idx
        bonds = np.concatenate([bonds, insert_bonds])

        # Update ensemble: Reflect the new total number of atoms.
        if ensemble.size > 0:
            ensemble["atom_num"] += num_new_atoms
            # If there are multiple ensemble entries, update all of them.
            for i in range(1, len(ensemble)):
                ensemble[i]["atom_coord_idx"] = (
                    ensemble[i - 1]["atom_coord_idx"] + ensemble[i - 1]["atom_num"]
                )
        fused = Structure(
            atoms=final_atoms,
            bonds=bonds,
            residues=final_residues,
            chains=chains,
            interfaces=structure1.interfaces.copy(),
            mask=structure1.mask.copy(),
            coords=final_coords,
            ensemble=ensemble,
        )
        _update_backbone_cyclization(structure1, fused, target_chain_idx)
        return fused

    @classmethod
    def extract_residues(
        self, structure, res_indices, res_reindex=False
    ) -> "Structure":
        """Extract residues with res_indices. Only retains the first ensemble.
        This does not reindex the asym_id in the chains attribute.
        This does not reindex the res_idx in the residues attribute.

        Parameters
        ----------
        structure : Structure
            Structure to extract from

        res_indices : np.ndarray
            Indices to extract, either as integer indices or as boolean mask

        """

        # Take subsets
        res_indices = np.arange(len(structure.residues))[res_indices]
        residues = structure.residues[res_indices].copy()
        atom_indices = np.concatenate(
            [
                np.arange(len(structure.atoms))[
                    res["atom_idx"] : res["atom_idx"] + res["atom_num"]
                ]
                for res in residues
            ]
        )
        return self.extract_atoms(structure, atom_indices, res_reindex)

    @classmethod
    def extract_atoms(self, structure, atom_indices, res_reindex=False) -> "Structure":
        """Extract atoms with atom_indices. Only retains the first ensemble.
        This does not reindex the asym_id in the chains attribute.
        This does not reindex the res_idx in the residues attribute.

        Parameters
        ----------
        structure : Structure
            Structure to extract from

        atom_indices : np.ndarray
            Indices to extract, either as integer indices or as boolean mask

        """

        # Take subsets in ascending canonical atom order so each residue's and
        # chain's selected atoms remain contiguous in the resulting table.
        atom_indices = np.unique(np.arange(len(structure.atoms))[atom_indices])
        atoms = structure.atoms[atom_indices].copy()

        # Include any residue that retains at least one selected atom (not just atom 0).
        atom_idx_set = set(atom_indices.tolist())
        res_indices = np.array(
            [
                i
                for i, res in enumerate(structure.residues)
                if any(
                    a in atom_idx_set
                    for a in range(
                        int(res["atom_idx"]), int(res["atom_idx"]) + int(res["atom_num"])
                    )
                )
            ],
            dtype=int,
        )
        residues = structure.residues[res_indices].copy()

        res_idx_set = set(res_indices.tolist())
        chain_indices = np.array(
            [
                i
                for i, chain in enumerate(structure.chains)
                if any(
                    r in res_idx_set
                    for r in range(
                        int(chain["res_idx"]), int(chain["res_idx"]) + int(chain["res_num"])
                    )
                )
            ],
            dtype=int,
        )
        assert len(chain_indices) > 0
        chains = structure.chains[chain_indices].copy()

        bonds = structure.bonds[
            np.isin(structure.bonds["atom_1"], atom_indices)
            & np.isin(structure.bonds["atom_2"], atom_indices)
        ].copy()

        interfaces = structure.interfaces[
            np.isin(structure.interfaces["chain_1"], chain_indices)
            & np.isin(structure.interfaces["chain_2"], chain_indices)
        ].copy()

        mask = structure.mask[chain_indices].copy()

        coords = structure.coords[atom_indices].copy()

        # coords contains model 0 only, so keep a single matching ensemble entry.
        ensemble = np.array([(0, len(atoms))], dtype=Ensemble)

        # Reindex atom_idx
        old_to_new = {old.item(): new for new, old in enumerate(atom_indices)}
        old_to_new_res = {old.item(): new for new, old in enumerate(res_indices)}

        res_chain_map = {}

        for i in range(len(residues)):
            original_atom_range = np.arange(
                residues[i]["atom_idx"],
                residues[i]["atom_idx"] + residues[i]["atom_num"],
            )
            selected_atoms_in_residue = np.intersect1d(
                original_atom_range, atom_indices
            )
            residues[i]["atom_num"] = len(selected_atoms_in_residue)
            residues[i]["atom_idx"] = old_to_new[
                int(selected_atoms_in_residue.min())
            ]
            residues[i]["atom_center"] = old_to_new.get(
                residues[i]["atom_center"].item(), -1
            )
            residues[i]["atom_disto"] = old_to_new.get(
                residues[i]["atom_disto"].item(), -1
            )

        for i in range(len(bonds)):
            atom_idx1 = bonds[i]["atom_1"].item()
            atom_idx2 = bonds[i]["atom_2"].item()
            if atom_idx1 in old_to_new and atom_idx2 in old_to_new:
                bonds[i]["atom_1"] = old_to_new[atom_idx1]
                bonds[i]["atom_2"] = old_to_new[atom_idx2]
                bonds[i]["res_1"] = old_to_new_res[bonds[i]["res_1"].item()]
                bonds[i]["res_2"] = old_to_new_res[bonds[i]["res_2"].item()]

        # Reindex residue table idx (note: this is not the res_idx in the residues)
        for i, chain in enumerate(chains):
            chain_atom_range = np.arange(
                chain["atom_idx"], chain["atom_idx"] + chain["atom_num"]
            )
            chain_res_range = np.arange(
                chain["res_idx"], chain["res_idx"] + chain["res_num"]
            )
            selected_atoms_in_chain = np.intersect1d(chain_atom_range, atom_indices)
            selected_residues_in_chain = np.intersect1d(chain_res_range, res_indices)
            if (
                len(selected_atoms_in_chain) == 0
                or len(selected_residues_in_chain) == 0
            ):
                raise ValueError(f"No selected atoms/residues found in chain {i}")
            chains[i]["atom_idx"] = selected_atoms_in_chain.min()
            chains[i]["res_idx"] = selected_residues_in_chain.min()
            chains[i]["atom_num"] = len(selected_atoms_in_chain)
            chains[i]["res_num"] = len(selected_residues_in_chain)

        for i, chain in enumerate(chains):
            orig_chain = structure.chains[chain_indices[i]]
            chain_start = orig_chain["res_idx"]
            chain_end = orig_chain["res_idx"] + orig_chain["res_num"]
            chain_res_indices = [r for r in res_indices if chain_start <= r < chain_end]
            res_chain_map[i] = {
                old.item(): new for new, old in enumerate(chain_res_indices)
            }

        for i in range(len(chains)):
            chains[i]["atom_idx"] = old_to_new[chains[i]["atom_idx"].item()]
            chains[i]["res_idx"] = old_to_new_res[chains[i]["res_idx"].item()]
            chains[i]["asym_id"] = i

        # reassign chains entity id
        entity_atom_counts = {}
        new_entity_id = max(chains["entity_id"]) + 1
        for i, chain in enumerate(chains):
            entity_id = chain["entity_id"]
            atom_num = chain["atom_num"]
            if entity_id in entity_atom_counts:
                if atom_num != entity_atom_counts[entity_id]:
                    chains[i]["entity_id"] = new_entity_id
                    new_entity_id += 1
            else:
                entity_atom_counts[entity_id] = atom_num

        # reindex res_index if res_reindex is True
        if res_reindex:
            for i, res in enumerate(residues):
                for chain_idx, chain in enumerate(chains):
                    chain_atom_start = chain["atom_idx"]
                    chain_atom_end = chain["atom_idx"] + chain["atom_num"]
                    if chain_atom_start <= res["atom_idx"] < chain_atom_end:
                        res_idx_item = res_indices[i]
                        residues[i]["res_idx"] = res_chain_map[chain_idx].get(
                            res_idx_item
                        )

        old_to_new_chains = {old.item(): new for new, old in enumerate(chain_indices)}
        for i in range(len(interfaces)):
            interfaces[i]["chain_1"] = old_to_new_chains[
                interfaces[i]["chain_1"].item()
            ]
            interfaces[i]["chain_2"] = old_to_new_chains[
                interfaces[i]["chain_2"].item()
            ]

        for i in range(len(bonds)):
            bonds[i]["chain_1"] = old_to_new_chains[bonds[i]["chain_1"].item()]
            bonds[i]["chain_2"] = old_to_new_chains[bonds[i]["chain_2"].item()]

        data = self(
            atoms=atoms,
            bonds=bonds,
            residues=residues,
            chains=chains,
            interfaces=interfaces,
            mask=mask,
            coords=coords,
            ensemble=ensemble,
        )
        return data

    @classmethod
    def add_side_chains(self, structure, residue_mask=None) -> "Structure":
        """Add side chains (if absent) for specified residues. Currently only supports amino acids.
        Parameters
        ----------
        structure : Structure
            Structure with potentially missing side chains
        residue_mask : np.ndarray
            Mask of residues to consider for side chain activation
        Returns
        -------
        Structure
            Structure with side chains added
        """
        if residue_mask is None:
            residue_mask = np.ones(len(structure.residues), dtype=bool)
        assert len(residue_mask) == len(structure.residues), (
            f"residue_mask.shape: {residue_mask.shape}, structure.residues.shape: {structure.residues.shape}"
        )

        # Update residues and atoms, also add old to new atom index mapping
        old_to_new_atom = {}
        residues_new = []
        atoms_new = []
        atom_idx = 0
        for i, res in enumerate(structure.residues):
            # Just copy residue and corresponding atoms if not a standard protein residue or UNK
            if res["name"] not in list(const.res_to_center_atom.keys())[:21]:
                atom_shift = atom_idx - int(res["atom_idx"])
                new_center = (
                    int(res["atom_center"]) + atom_shift
                    if int(res["atom_center"]) >= 0
                    else -1
                )
                new_disto = (
                    int(res["atom_disto"]) + atom_shift
                    if int(res["atom_disto"]) >= 0
                    else -1
                )
                residues_new.append(
                    (
                        res["name"],
                        res["res_type"],
                        res["res_idx"],
                        atom_idx,
                        res["atom_num"],
                        new_center,
                        new_disto,
                        res["is_standard"],
                        res["is_present"],
                    )
                )
                for j, atom in enumerate(
                    structure.atoms[res["atom_idx"] : res["atom_idx"] + res["atom_num"]]
                ):
                    old_to_new_atom[res["atom_idx"].item() + j] = atom_idx + j
                    atoms_new.append(atom)
                atom_idx += res["atom_num"]
                continue

            # Change num_atoms if residue is not masked and does not have a side chain
            adding_side_chains = residue_mask[i] and (
                res["atom_num"] == 4 and res["name"] != "GLY"
            )
            if adding_side_chains:
                ref_atoms = const.ref_atoms[res["name"]]
                atom_num = len(ref_atoms)
            else:
                atom_num = res["atom_num"]

            # Adjust other residue fields
            atom_center = atom_idx + const.res_to_center_atom_id[res["name"]]
            atom_disto = atom_idx + const.res_to_disto_atom_id[res["name"]]
            residues_new.append(
                (
                    res["name"],
                    res["res_type"],
                    res["res_idx"],
                    atom_idx,
                    atom_num,
                    atom_center,
                    atom_disto,
                    res["is_standard"],
                    res["is_present"],
                )
            )

            # Copy backbone atoms
            for j, atom in enumerate(
                structure.atoms[res["atom_idx"] : res["atom_idx"] + res["atom_num"]]
            ):
                old_to_new_atom[res["atom_idx"].item() + j] = atom_idx + j
                atoms_new.append(atom)

            # Add side chain atoms
            if adding_side_chains:
                for atom_name in ref_atoms[4:]:
                    atoms_new.append(
                        (
                            atom_name,
                            np.zeros(3),
                            True,  # is_present
                            100.0,  # bfactor
                            0.0,  # plddt
                        )
                    )

            atom_idx += atom_num

        # Adjust other structure fields based on new residues and atoms
        residues_new = np.array(residues_new, dtype=Residue)
        atoms_new = np.array(atoms_new, dtype=Atom)
        coords_new = np.array([(atom["coords"],) for atom in atoms_new], dtype=Coords)
        chains_new = structure.chains.copy()
        for i, chain in enumerate(chains_new):
            first_res = residues_new[chain["res_idx"]]
            last_res = residues_new[chain["res_idx"] + chain["res_num"] - 1]
            chain["atom_idx"] = first_res["atom_idx"]
            chain["atom_num"] = (
                last_res["atom_idx"] + last_res["atom_num"] - first_res["atom_idx"]
            )

        bonds_new = []
        for bond in structure.bonds:
            c1, c2, r1, r2, a1, a2, t = bond
            a1 = old_to_new_atom[a1]
            a2 = old_to_new_atom[a2]
            bonds_new.append((c1, c2, r1, r2, a1, a2, t))
        bonds_new = np.array(bonds_new, dtype=Bond)
        # Set coords for side chains present (this handles the case when side chains are already
        # in the structure but have is_present==False)
        standard_protein_names = set(list(const.res_to_center_atom.keys())[:21])
        for res in residues_new[residue_mask]:
            if res["name"] not in standard_protein_names:
                continue
            side_chain_idx = slice(
                int(res["atom_idx"]) + 4, int(res["atom_idx"]) + int(res["atom_num"])
            )
            atoms_new[side_chain_idx]["is_present"] = True

        ensemble_new = np.array([(0, len(atoms_new))], dtype=Ensemble)
        return self(
            atoms=atoms_new,
            bonds=bonds_new,
            residues=residues_new,
            chains=chains_new,
            interfaces=structure.interfaces,
            mask=structure.mask,
            coords=coords_new,
            ensemble=ensemble_new,
        )

    @classmethod
    def empty_protein(self, seq_len: int, res_name: str = "GLY") -> "Structure":
        assert res_name == "GLY", (
            "Not implemented for anything other than GLY yet. To make it work for others, you also have to add the correct atom charges to atom data instead of always adding 0."
        )
        res_data = []
        atom_data = []
        coords_data = []
        atom_num = len(const.ref_atoms[res_name])
        center_idx = const.res_to_center_atom_id[res_name]
        disto_idx = const.res_to_disto_atom_id[res_name]
        atom_idx = 0
        for idx in range(seq_len):
            res_data.append(
                (
                    res_name,
                    const.token_ids[res_name],
                    idx,
                    atom_idx,
                    atom_num,
                    atom_idx + center_idx,
                    atom_idx + disto_idx,
                    True,
                    True,
                )
            )

            # add atoms
            for jdx in range(atom_num):
                atom_name = const.ref_atoms[res_name][jdx]
                atom_data.append(
                    (
                        atom_name,
                        [0.0, 0.0, 0.0],
                        True,
                        0,
                        0,
                    )
                )
                coords_data.append(([0.0, 0.0, 0.0],))
                atom_idx += 1

        chain_data = [
            (
                "A",
                const.chain_type_ids["PROTEIN"],
                0,
                0,
                0,
                0,
                len(atom_data),
                0,
                len(res_data),
                0,  # cyclic_period
                0,  # symmetric_group
            )
        ]

        data = self(
            atoms=np.array(atom_data, dtype=Atom),
            bonds=np.array([], dtype=Bond),
            residues=np.array(res_data, dtype=Residue),
            chains=np.array(chain_data, dtype=Chain),
            interfaces=np.array([], dtype=Interface),
            mask=np.ones(len(chain_data), dtype=bool),
            coords=np.array(coords_data, dtype=Coords),
            ensemble=np.array([(0, len(atom_data))], dtype=Ensemble),
        )
        return data

    @classmethod
    def from_feat_batch(
        self, feat: Dict[str, torch.Tensor], res_atoms_only: bool = False
    ) -> "Structure":
        sample = {k: v.squeeze() for k, v in feat.items()}
        self.from_feat(sample, res_atoms_only=res_atoms_only)

    @classmethod
    def from_feat(
        self, feat: Dict[str, torch.Tensor], res_atoms_only: bool = False
    ) -> "Structure":
        return self._from_feat(
            id=feat["id"],
            entity_id=feat["entity_id"].cpu(),
            asym_id=feat["asym_id"].cpu(),
            sym_id=feat["sym_id"].cpu(),
            mol_type=feat["mol_type"].cpu(),
            res_type=torch.argmax(feat["res_type"], dim=-1).cpu(),
            coords=feat["coords"].squeeze().cpu(),
            type_bonds=feat["type_bonds"].cpu(),
            structure_bonds=feat["structure_bonds"],
            new_to_old_atomidx=feat["new_to_old_atomidx"].cpu(),
            ref_element=torch.argmax(feat["ref_element"].int(), dim=-1).squeeze().cpu(),
            ref_charge=feat["ref_charge"].cpu(),
            ref_atom_name_chars=torch.argmax(
                feat["ref_atom_name_chars"].int(), dim=-1
            ).cpu(),
            atom_to_token=torch.argmax(feat["atom_to_token"].int(), dim=-1).cpu(),
            residue_index=feat["residue_index"].cpu(),
            atom_resolved_mask=feat["atom_resolved_mask"].cpu(),
            design_mask=feat["design_mask"].cpu(),
            atom_pad_mask=feat["atom_pad_mask"].cpu(),
            is_standard=feat["is_standard"].cpu(),
            ccd=feat["ccd"].cpu(),
            token_to_res_old=feat["token_to_res"].cpu(),
            res_atoms_only=res_atoms_only,
        )

    @classmethod
    def _from_feat(
        self,
        id: str,
        asym_id: torch.Tensor,
        entity_id: torch.Tensor,
        sym_id: torch.Tensor,
        mol_type: torch.Tensor,
        res_type: torch.Tensor,
        ref_element: torch.Tensor,
        ref_charge: torch.Tensor,
        ref_atom_name_chars: torch.Tensor,
        coords: torch.Tensor,
        type_bonds: torch.Tensor,
        structure_bonds: np.ndarray,
        new_to_old_atomidx: torch.Tensor,
        atom_to_token: torch.Tensor,
        residue_index: torch.Tensor,
        atom_resolved_mask: torch.Tensor,
        design_mask: torch.Tensor,
        atom_pad_mask: torch.Tensor,
        is_standard: torch.Tensor,
        ccd: torch.Tensor,
        token_to_res_old: torch.Tensor,
        res_atoms_only: bool = False,
    ) -> "Structure":
        """Executing this function can take around 0.15 seconds."""

        assert len(coords.shape) == 2, f"coords.shape: {coords.shape}"
        assert len(ref_element.shape) == 1, f"ref_element.shape: {ref_element.shape}"
        assert len(atom_to_token.shape) == 1, (
            f"atom_to_token.shape: {atom_to_token.shape}"
        )
        assert len(res_type.shape) == 1, f"res_type.shape: {res_type.shape}"
        assert len(type_bonds.shape) == 2, f"type_bonds.shape: {type_bonds.shape}"

        assert not res_atoms_only, (
            "res_atoms_only for structure from features is not finished implementing yet. I started it (see res_atoms_only), but this still leaves some non res atoms behind"
        )
        # remove token padding if there is any
        not_padding_selector = torch.where(res_type != const.token_ids["<pad>"])[0]
        asym_id = asym_id[not_padding_selector]
        entity_id = entity_id[not_padding_selector]
        sym_id = sym_id[not_padding_selector]
        mol_type = mol_type[not_padding_selector]
        res_type = res_type[not_padding_selector]
        residue_index = residue_index[not_padding_selector]
        design_mask = design_mask[not_padding_selector]
        ccd = ccd[not_padding_selector]
        type_bonds = type_bonds[
            : len(not_padding_selector), : len(not_padding_selector)
        ]
        token_to_res_old = token_to_res_old[not_padding_selector]

        # remove atom padding if there is any
        atom_pad = atom_pad_mask.bool()
        ref_element = ref_element[atom_pad]
        ref_charge = ref_charge[atom_pad]
        ref_atom_name_chars = ref_atom_name_chars[atom_pad]
        coords = coords[atom_pad]
        atom_to_token = atom_to_token[atom_pad]
        atom_resolved_mask = atom_resolved_mask[atom_pad]

        # Move to CPU/NumPy once to avoid O(R^2) and per-atom tensor overhead.
        asym_np = asym_id.detach().cpu().numpy()
        res_idx_np = residue_index.detach().cpu().numpy()
        mol_type_np = mol_type.detach().cpu().numpy()
        res_type_np = res_type.detach().cpu().numpy()
        entity_id_np = entity_id.detach().cpu().numpy()
        sym_id_np = sym_id.detach().cpu().numpy()
        design_mask_np = design_mask.detach().cpu().numpy().astype(bool)
        is_standard_np = is_standard.detach().cpu().numpy()
        ccd_list = ccd.detach().cpu().tolist()
        atom_to_token_np = atom_to_token.detach().cpu().numpy()
        atom_resolved_np = atom_resolved_mask.detach().cpu().numpy()
        coords_np = coords.detach().cpu().numpy()
        atom_name_chars_list = ref_atom_name_chars.detach().cpu().tolist()
        token_to_res_old_np = token_to_res_old.detach().cpu().numpy()
        if len(new_to_old_atomidx) == len(atom_pad):
            new_to_old_atomidx = new_to_old_atomidx[atom_pad]
        new_to_old_atomidx_np = new_to_old_atomidx.detach().cpu().numpy()

        # Group tokens by (asym_id, residue_index) in first-seen order: O(R)
        n_tokens_valid = len(asym_np)
        res_groups: dict[tuple[int, int], list[int]] = {}
        for tok_idx, (a, r) in enumerate(zip(asym_np.tolist(), res_idx_np.tolist())):
            res_groups.setdefault((a, r), []).append(tok_idx)

        # Count atoms and presence per token in O(A)
        bin_len = (
            max(n_tokens_valid, int(atom_to_token_np.max()) + 1)
            if atom_to_token_np.size
            else n_tokens_valid
        )
        tok_atom_counts = np.bincount(atom_to_token_np, minlength=bin_len)
        tok_has_resolved = np.zeros(bin_len, dtype=bool)
        resolved_atom_tokens = atom_to_token_np[atom_resolved_np.astype(bool)]
        if resolved_atom_tokens.size:
            tok_has_resolved[resolved_atom_tokens] = True

        # Create residue data in O(R)
        atom_idx = 0
        designed_atoms: list[int] = []
        designed_residues: list[int] = []
        res_data = []
        token_to_restable = np.empty(n_tokens_valid, dtype=np.int64)
        res_table_idx = 0
        res_chain_id = []
        res_mol_type = []
        res_sym_id = []
        chain_ids: list[int] = []

        for token_selector in res_groups.values():
            for tok_idx in token_selector:
                token_to_restable[tok_idx] = res_table_idx

            atom_num = sum(int(tok_atom_counts[t]) for t in token_selector)
            first_tok = token_selector[0]
            first_mol_type = int(mol_type_np[first_tok])
            first_res_type = int(res_type_np[first_tok])

            if (
                const.chain_types[first_mol_type] == "NONPOLYMER"
                or not bool(is_standard_np[first_tok])
            ):
                center_idx = disto_idx = 0
            else:
                token_name = const.tokens[first_res_type]
                center_idx = const.res_to_center_atom_id[token_name]
                disto_idx = const.res_to_disto_atom_id[token_name]
                if center_idx >= atom_num:
                    center_idx = 0
                if disto_idx >= atom_num:
                    disto_idx = 0

            res_is_present = any(bool(tok_has_resolved[t]) for t in token_selector)
            res_data.append(
                (
                    numeric_to_string(ccd_list[first_tok]),
                    first_res_type,
                    int(res_idx_np[first_tok]),
                    atom_idx,
                    atom_num,
                    atom_idx + center_idx,
                    atom_idx + disto_idx,
                    bool(is_standard_np[first_tok]),
                    # A missing representative atom does not make the whole
                    # residue absent, including residues with atomized tokens.
                    res_is_present,
                )
            )

            chain_id = int(asym_np[first_tok])
            if res_table_idx == 0 or res_chain_id[-1] != chain_id:
                chain_ids.append(chain_id)
            res_chain_id.append(chain_id)
            res_mol_type.append(first_mol_type)
            res_sym_id.append(int(sym_id_np[first_tok]))
            if design_mask_np[first_tok]:
                designed_residues.append(res_table_idx)
                designed_atoms.extend(range(atom_idx, atom_idx + atom_num))

            atom_idx += atom_num
            res_table_idx += 1

        total_atoms_built = atom_idx
        res_chain_id_np = np.asarray(res_chain_id, dtype=np.int64)
        res_data_array = np.array(res_data, dtype=Residue)

        # Build atom and coordinate structured arrays directly in O(A)
        masked_coords = coords_np[:total_atoms_built] * atom_resolved_np[
            :total_atoms_built, None
        ]
        atoms_array = np.zeros(total_atoms_built, dtype=Atom)
        if total_atoms_built > 0:
            atoms_array["name"] = [
                numeric_to_string(chars)
                for chars in atom_name_chars_list[:total_atoms_built]
            ]
            atoms_array["coords"] = masked_coords
            atoms_array["is_present"] = atom_resolved_np[:total_atoms_built]
        coords_array = np.empty(total_atoms_built, dtype=Coords)
        if total_atoms_built > 0:
            coords_array["coords"] = masked_coords

        # Create bond data with O(1) index maps
        bond_data = []
        if len(structure_bonds) > 0:
            chain_id_to_idx: dict[int, int] = {}
            for idx_c, cid in enumerate(chain_ids):
                chain_id_to_idx.setdefault(cid, idx_c)
            res_old_to_token: dict[int, int] = {}
            for tok_i, r_old in enumerate(token_to_res_old_np.tolist()):
                res_old_to_token.setdefault(r_old, tok_i)
            old_to_new_atom: dict[int, int] = {}
            for new_i, old_i in enumerate(new_to_old_atomidx_np.tolist()):
                old_to_new_atom.setdefault(old_i, new_i)

            for bond in structure_bonds:
                c1_raw = int(bond["chain_1"])
                c2_raw = int(bond["chain_2"])
                r1_raw = int(bond["res_1"])
                r2_raw = int(bond["res_2"])
                a1_raw = int(bond["atom_1"])
                a2_raw = int(bond["atom_2"])
                if (
                    c1_raw in chain_id_to_idx
                    and c2_raw in chain_id_to_idx
                    and r1_raw in res_old_to_token
                    and r2_raw in res_old_to_token
                    and a1_raw in old_to_new_atom
                    and a2_raw in old_to_new_atom
                ):
                    bond_data.append(
                        (
                            chain_id_to_idx[c1_raw],
                            chain_id_to_idx[c2_raw],
                            int(token_to_restable[res_old_to_token[r1_raw]]),
                            int(token_to_restable[res_old_to_token[r2_raw]]),
                            old_to_new_atom[a1_raw],
                            old_to_new_atom[a2_raw],
                            bond["type"],
                        )
                    )

        # determine entity ids
        seqs_to_id = {}
        id_counter = 0
        res_entity_id = []
        chain_res_selectors = [
            np.flatnonzero(res_chain_id_np == chain_id) for chain_id in chain_ids
        ]
        for chain_res_selector in chain_res_selectors:
            seq = "".join(res_data_array["name"][chain_res_selector])
            if seq not in seqs_to_id:
                seqs_to_id[seq] = id_counter
                id_counter += 1
            res_entity_id.extend([seqs_to_id[seq]] * len(chain_res_selector))

        # make chain data
        chain_data = []
        total_res = 0
        total_atoms = 0
        for chain_id, chain_res_selector in zip(chain_ids, chain_res_selectors):
            chain_number = chain_id // 26 + 1
            chain_letter = chr(65 + chain_id % 26)
            num_atoms = int(res_data_array["atom_num"][chain_res_selector].sum())
            first_res = int(chain_res_selector[0])
            chain_data.append(
                (
                    chain_letter + str(chain_number),
                    res_mol_type[first_res],
                    res_entity_id[first_res],
                    res_sym_id[first_res],
                    chain_id,
                    res_data[first_res][3],
                    num_atoms,
                    total_res,
                    len(chain_res_selector),
                    0,  # cyclic_period
                    0,  # symmetric_group
                )
            )
            total_res += len(chain_res_selector)
            total_atoms += num_atoms
        assert total_atoms == total_atoms_built
        assert total_res == len(res_data)

        chains = np.array(chain_data, dtype=Chain)

        # Check same entity id have same number of atoms
        if not all(
            len({c["atom_num"] for c in chains if c["entity_id"] == entity}) == 1
            for entity in {c["entity_id"] for c in chains}
        ):
            print(
                "Warning in Structure._from_feat(): There are two chains with the same entity_id, but with a different number of atoms."
            )

        data = self(
            atoms=atoms_array,
            bonds=np.array(bond_data, dtype=Bond),
            residues=res_data_array,
            chains=chains,
            interfaces=np.array([], dtype=Interface),
            mask=np.ones(len(chain_data), dtype=bool),
            coords=coords_array,
            ensemble=np.array([(0, total_atoms_built)], dtype=Ensemble),
        )
        return data, np.array(designed_atoms), np.array(designed_residues)

    def remove_invalid_chains(self) -> "Structure":  # noqa: PLR0915
        """Remove invalid chains.

        Parameters
        ----------
        structure : Structure
            The structure to process.

        Returns
        -------
        Structure
            The structure with masked chains removed.

        """
        entity_counter = {}
        atom_idx, res_idx, chain_idx = 0, 0, 0
        atoms, residues, chains = [], [], []
        atom_map, res_map, chain_map = {}, {}, {}
        for i, chain in enumerate(self.chains):
            # Skip masked chains
            if not self.mask[i]:
                continue

            # Update entity counter
            entity_id = chain["entity_id"]
            if entity_id not in entity_counter:
                entity_counter[entity_id] = 0
            else:
                entity_counter[entity_id] += 1

            # Update the chain
            new_chain = chain.copy()
            new_chain["atom_idx"] = atom_idx
            new_chain["res_idx"] = res_idx
            new_chain["asym_id"] = chain_idx
            new_chain["sym_id"] = entity_counter[entity_id]
            chains.append(new_chain)
            chain_map[i] = chain_idx
            chain_idx += 1

            # Add the chain residues
            res_start = chain["res_idx"]
            res_end = chain["res_idx"] + chain["res_num"]
            for j, res in enumerate(self.residues[res_start:res_end]):
                # Update the residue
                new_res = res.copy()
                new_res["atom_idx"] = atom_idx
                new_res["atom_center"] = (
                    atom_idx + new_res["atom_center"] - res["atom_idx"]
                )
                new_res["atom_disto"] = (
                    atom_idx + new_res["atom_disto"] - res["atom_idx"]
                )
                residues.append(new_res)
                res_map[res_start + j] = res_idx
                res_idx += 1

                # Update the atoms
                start = res["atom_idx"]
                end = res["atom_idx"] + res["atom_num"]
                atoms.append(self.atoms[start:end])
                atom_map.update({k: atom_idx + k - start for k in range(start, end)})
                atom_idx += res["atom_num"]

        # Concatenate the tables
        atoms = np.concatenate(atoms, dtype=Atom)
        residues = np.array(residues, dtype=Residue)
        chains = np.array(chains, dtype=Chain)

        # Update bonds
        bonds = []
        for bond in self.bonds:
            chain_1 = bond["chain_1"]
            chain_2 = bond["chain_2"]
            res_1 = bond["res_1"]
            res_2 = bond["res_2"]
            atom_1 = bond["atom_1"]
            atom_2 = bond["atom_2"]
            if (atom_1 in atom_map) and (atom_2 in atom_map):
                new_bond = bond.copy()
                new_bond["chain_1"] = chain_map[chain_1]
                new_bond["chain_2"] = chain_map[chain_2]
                new_bond["res_1"] = res_map[res_1]
                new_bond["res_2"] = res_map[res_2]
                new_bond["atom_1"] = atom_map[atom_1]
                new_bond["atom_2"] = atom_map[atom_2]
                bonds.append(new_bond)

        # Create arrays
        bonds = np.array(bonds, dtype=Bond)
        interfaces = np.array([], dtype=Interface)
        mask = np.ones(len(chains), dtype=bool)
        coords = [(x,) for x in atoms["coords"]]
        coords = np.array(coords, Coords)
        ensemble = np.array([(0, len(coords))], dtype=Ensemble)

        return Structure(
            atoms=atoms,
            bonds=bonds,
            residues=residues,
            chains=chains,
            interfaces=interfaces,
            mask=mask,
            coords=coords,
            ensemble=ensemble,
        )


def biotite_array_from_feat(feat):
    struc, _, _ = Structure.from_feat(feat)

    mapped_chain_ids = map_chain_names_unique(struc.chains, strip_digits=True)

    ref_charge = feat["ref_charge"]
    if torch.is_tensor(ref_charge):
        ref_charge_np = ref_charge.detach().cpu().numpy()
    else:
        ref_charge_np = np.asarray(ref_charge)

    formal_charges = const.formal_charges

    all_atoms = struc.atoms
    all_atom_names = all_atoms["name"].tolist()
    all_atom_present = all_atoms["is_present"].tolist()
    all_coords = struc.coords["coords"]

    keep_indices: list[int] = []
    out_chain_ids: list[str] = []
    out_res_ids: list[int] = []
    out_res_names: list[str] = []
    out_atom_names: list[str] = []
    out_elements: list[str] = []
    out_charges: list[int] = []

    for chain, chain_id in zip(struc.chains, mapped_chain_ids):
        res_start = int(chain["res_idx"])
        res_end = res_start + int(chain["res_num"])
        residues = struc.residues[res_start:res_end]

        for res in residues:
            # Missing residues are in the seqres but not in the residue table
            if not res["is_present"]:
                continue

            res_name = res["name"].item()
            res_id = int(res["res_idx"])
            res_formal = formal_charges.get(res_name)
            atom_start = int(res["atom_idx"])
            atom_end = atom_start + int(res["atom_num"])

            for atom_idx in range(atom_start, atom_end):
                # Skip missing atoms
                if not all_atom_present[atom_idx]:
                    continue

                atom_name = all_atom_names[atom_idx]
                element = elem_from_name(atom_name, res_name)

                # Skip fake/mask atoms on polymer residues without colliding with real ligand atoms.
                if is_fake_or_mask_atom_name(atom_name, int(chain["mol_type"])):
                    assert (
                        element == const.fake_element or element == const.mask_element
                    ), "Atom name not consistent with element for possible fake atom."
                    continue

                if res_formal is not None:
                    charge = int(res_formal[atom_name])
                else:
                    charge = int(ref_charge_np[atom_idx])

                keep_indices.append(atom_idx)
                out_chain_ids.append(chain_id)
                out_res_ids.append(res_id)
                out_res_names.append(res_name)
                out_atom_names.append(atom_name)
                out_elements.append(element)
                out_charges.append(charge)

    n_atoms = len(keep_indices)
    atom_array = biotite.structure.AtomArray(n_atoms)
    if n_atoms > 0:
        atom_array.coord = np.asarray(all_coords[keep_indices], dtype=np.float32)
        atom_array.chain_id = np.array(out_chain_ids, dtype=atom_array.chain_id.dtype)
        atom_array.res_id = np.array(out_res_ids, dtype=np.int64)
        atom_array.res_name = np.array(out_res_names, dtype=atom_array.res_name.dtype)
        atom_array.atom_name = np.array(out_atom_names, dtype=atom_array.atom_name.dtype)
        atom_array.element = np.array(out_elements, dtype=atom_array.element.dtype)
        atom_array.set_annotation("charge", np.array(out_charges, dtype=np.int64))
    else:
        atom_array.set_annotation("charge", np.empty(0, dtype=np.int64))
    atom_array.bonds = biotite.structure.connect_via_residue_names(atom_array)

    # add design mask (indexed by keep_indices on CPU so fake/mask atoms and CUDA tensors work)
    atom_pad_mask = feat["atom_pad_mask"].detach().cpu().bool()
    atom_to_token_cpu = feat["atom_to_token"].detach().cpu().float()
    keep_idx_t = torch.tensor(keep_indices, dtype=torch.long)

    design_mask = feat["design_mask"].detach().cpu().bool()
    design_resolved_mask = design_mask & feat["token_resolved_mask"].detach().cpu().bool()
    atom_design_resolved_mask = (
        (atom_to_token_cpu @ design_resolved_mask.unsqueeze(-1).float())
        .bool()
        .squeeze(-1)
    )
    atom_array.add_annotation("is_design", bool)
    atom_array.is_design = (
        atom_design_resolved_mask[atom_pad_mask][keep_idx_t].numpy()
        if n_atoms > 0
        else np.empty(0, dtype=bool)
    )

    # add chain design mask
    chain_design_mask = feat["chain_design_mask"].detach().cpu().bool()
    atom_chain_design_mask = (
        (atom_to_token_cpu @ chain_design_mask.unsqueeze(-1).float())
        .bool()
        .squeeze(-1)
    )
    atom_array.add_annotation("is_chain_design", bool)
    atom_array.is_chain_design = (
        atom_chain_design_mask[atom_pad_mask][keep_idx_t].numpy()
        if n_atoms > 0
        else np.empty(0, dtype=bool)
    )

    return atom_array


####################################################################################################
# MSA
####################################################################################################


MSAResidue = [
    ("res_type", np.dtype("i1")),
]

MSADeletion = [
    ("res_idx", np.dtype("i4")),
    ("deletion", np.dtype("i4")),
]

MSASequence = [
    ("seq_idx", np.dtype("i4")),
    ("taxonomy", np.dtype("i4")),
    ("res_start", np.dtype("i4")),
    ("res_end", np.dtype("i4")),
    ("del_start", np.dtype("i4")),
    ("del_end", np.dtype("i4")),
]


@dataclass(frozen=True, slots=True)
class MSA(NumpySerializable):
    """MSA datatype."""

    sequences: np.ndarray
    deletions: np.ndarray
    residues: np.ndarray


####################################################################################################
# TEMPLATE
####################################################################################################

TemplateCoordinates = [
    ("res_idx", np.dtype("i4")),
    ("res_type", np.dtype("i1")),
    ("frame_rot", np.dtype("9f4")),
    ("frame_t", np.dtype("3f4")),
    ("coords_cb", np.dtype("3f4")),
    ("coords_ca", np.dtype("3f4")),
    ("mask_frame", np.dtype("?")),
    ("mask_cb", np.dtype("?")),
    ("mask_ca", np.dtype("?")),
]


@dataclass(frozen=True, slots=True)
class Template(NumpySerializable):
    """Template datatype."""

    coordinates: np.ndarray


####################################################################################################
# RECORD
####################################################################################################


@dataclass(frozen=True)
class StructureInfo:
    """StructureInfo datatype."""

    resolution: Optional[float] = None
    method: Optional[str] = None
    deposited: Optional[str] = None
    released: Optional[str] = None
    revised: Optional[str] = None
    num_chains: Optional[int] = None
    num_interfaces: Optional[int] = None
    pH: Optional[float] = None
    temperature: Optional[float] = None


@dataclass(frozen=False)
class ChainInfo:
    """ChainInfo datatype."""

    chain_id: int
    chain_name: str
    mol_type: int
    cluster_id: Union[str, int]
    msa_id: Union[str, int]
    num_residues: int
    valid: bool = True
    entity_id: Optional[Union[str, int]] = None


@dataclass(frozen=True)
class InterfaceInfo:
    """InterfaceInfo datatype."""

    chain_1: int
    chain_2: int
    valid: bool = True


@dataclass(frozen=True)
class TemplateInfo:
    """InterfaceInfo datatype."""

    name: str
    query_chain: str
    query_st: int
    query_en: int
    template_chain: str
    template_st: int
    template_en: int


@dataclass(frozen=True, slots=True)
class ConfidenceInfo:
    """ConfidenceInfo datatype."""

    confidence_score: Optional[float] = None
    ptm: Optional[float] = None
    iptm: Optional[float] = None
    ligand_iptm: Optional[float] = None
    protein_iptm: Optional[float] = None
    complex_plddt: Optional[float] = None
    complex_iplddt: Optional[float] = None
    complex_pde: Optional[float] = None
    complex_ipde: Optional[float] = None
    chains_ptm: Optional[dict] = None
    pair_chains_iptm: Optional[dict] = None


@dataclass(frozen=True)
class Record(JSONSerializable):
    """Record datatype."""

    id: str
    structure: StructureInfo
    chains: list[ChainInfo]
    interfaces: list[InterfaceInfo]
    templates: Optional[list[TemplateInfo]] = None


####################################################################################################
# DESIGN INFO
####################################################################################################


@dataclass(frozen=True)
class DesignInfo(NumpySerializable):
    """Design Info datatype."""

    res_design_mask: npt.NDArray[np.bool_]
    res_structure_groups: npt.NDArray[np.int_]
    res_ss_types: npt.NDArray[np.int_]
    res_binding_type: npt.NDArray[np.int_]
    res_aa_constraint_mask: npt.NDArray[np.float32]  # Shape: (num_residues, 20), 0=allowed, 1=disallowed

    @classmethod
    def is_valid(self, info: "DesignInfo") -> bool:
        """Check if design info is valid"""

        assert (
            len(info.res_design_mask) == len(info.res_structure_groups)
            and len(info.res_structure_groups) == len(info.res_ss_types)
            and len(info.res_ss_types) == len(info.res_binding_type)
            and len(info.res_aa_constraint_mask) == len(info.res_design_mask)
        ), (
            "There must be a bug in the code. All residue level design info objects should have the same length."
        )

        if any(info.res_design_mask.astype(bool) & (info.res_structure_groups != 0)):
            msg = "[WARNING]: There were residues that have a structure group specified and are set to be designed. Make sure that you want to specify the backbone structure of designed residues."
            print(msg)

        if any(info.res_design_mask.astype(bool) & (info.res_binding_type != 0)):
            msg = "Misspecified design info. There were residues that have a binding type specified and are set to be designed. Only target residues can have a binding type specified since this feature indicates where the design should bind."
            raise ValueError(msg)

        if any(~info.res_design_mask.astype(bool) & (info.res_ss_types != 0)):
            msg = "Misspecified design info. There were residues that have a secondary structure type specified but are not set to be designed."
            raise ValueError(msg)

        # Validate residue constraints
        has_constraints = info.res_aa_constraint_mask.any(axis=1)
        if any(has_constraints & ~info.res_design_mask.astype(bool)):
            warnings.warn(
                "Residue constraints specified for non-designed residues "
                "will be ignored during inverse folding.",
                UserWarning,
                stacklevel=2,
            )

        # Check if any designed position has ALL amino acids blocked
        all_blocked = info.res_aa_constraint_mask.all(axis=1)
        if any(all_blocked & info.res_design_mask.astype(bool)):
            msg = "Invalid residue constraints: some designed positions have all amino acids disallowed."
            raise ValueError(msg)

        return True


####################################################################################################
# TARGET
####################################################################################################


@dataclass(frozen=True)
class Target:
    """Target datatype."""

    record: Record
    structure: Structure
    design_info: Optional[DesignInfo] = None
    sequences: Optional[dict[str, str]] = None
    templates: Optional[dict[str, Structure]] = None
    extra_mols: Optional[dict[str, Mol]] = None
    source_context: Optional[dict] = None


@dataclass(frozen=True, slots=True)
class Manifest(JSONSerializable):
    """Manifest datatype."""

    records: List[Record]

    @classmethod
    def load(cls: "JSONSerializable", path: Path) -> "JSONSerializable":
        """Load the object from a JSON file.

        Parameters
        ----------
        path : Path
            The path to the file.

        Returns
        -------
        Serializable
            The loaded object.

        Raises
        ------
        TypeError
            If the file is not a valid manifest file.

        """
        with path.open("r") as f:
            data = json.load(f)
            # New format
            if isinstance(data, dict):
                manifest = cls.from_dict(data)

            # Backward compatibility
            elif isinstance(data, list):
                records = [Record.from_dict(r) for r in data]
                manifest = cls(records=records)
            else:
                msg = "Invalid manifest file."
                raise TypeError(msg)

        return manifest


####################################################################################################
# TOKENS
####################################################################################################

# These need to contain a multiple of 4 bytes
Token = [
    ("token_idx", np.dtype("i4")),
    ("atom_idx", np.dtype("i4")),
    ("atom_num", np.dtype("i4")),
    ("res_idx", np.dtype("i4")),
    ("res_type", np.dtype("i4")),
    ("res_name", np.dtype("<U8")),
    ("sym_id", np.dtype("i4")),
    ("asym_id", np.dtype("i4")),
    ("entity_id", np.dtype("i4")),
    ("mol_type", np.dtype("i1")),
    ("center_idx", np.dtype("i4")),
    ("disto_idx", np.dtype("i4")),
    ("center_coords", np.dtype("3f4")),
    ("disto_coords", np.dtype("3f4")),
    ("resolved_mask", np.dtype("?")),
    ("disto_mask", np.dtype("?")),
    ("modified", np.dtype("?")),
    ("frame_rot", np.dtype("9f4")),
    ("frame_t", np.dtype("3f4")),
    ("frame_mask", np.dtype("i4")),
    ("cyclic_period", np.dtype("i4")),
    ("is_standard", np.dtype("?")),
    ("design_mask", np.dtype("?")),
    ("binding_type", np.dtype("i4")),
    ("structure_group", np.dtype("i4")),
    ("aa_constraint_mask", np.dtype("20f4")),  # Per-residue AA constraints: 20 floats (one per canonical AA)
    ("ccd", np.dtype("5i4")),
    ("target_msa_mask", np.dtype("?")),
    ("design_ss_mask", np.dtype("?")),
    ("feature_asym_id", np.dtype("i4")),
    ("feature_res_idx", np.dtype("i4")),
    ("symmetric_group", np.dtype("i4")),
]

TokenBond = [
    ("token_1", np.dtype("i4")),
    ("token_2", np.dtype("i4")),
    ("type", np.dtype("i1")),
]


@dataclass(frozen=True)
class Tokenized:
    """Tokenized datatype."""

    tokens: np.ndarray
    bonds: np.ndarray
    structure: Structure
    token_to_res: Optional[np.ndarray] = None


####################################################################################################
# INPUT
####################################################################################################


@dataclass(frozen=True, slots=True)
class Input:
    """Input datatype."""

    tokens: np.ndarray
    bonds: np.ndarray
    token_to_res: np.ndarray
    structure: Structure
    msa: Dict[str, MSA]
    templates: Dict[str, list[Template]]
    record: Optional[Record] = None
