from collections.abc import Mapping
from dataclasses import dataclass
from dataclasses import replace, astuple
from collections import defaultdict
import math
from pathlib import Path
import random
import re
from typing import Optional
from copy import deepcopy

import numpy as np
from rdkit import Chem, rdBase
from rdkit.Chem import AllChem
from rdkit.Chem.rdchem import Conformer, Mol
from rdkit.Chem.rdMolDescriptors import CalcNumHeavyAtoms
from scipy.spatial.distance import cdist

from boltzgen.data import const
from boltzgen.data import source_context as source_context_utils
from boltzgen.data.mol import load_molecules
from boltzgen.data.parse.mmcif import parse_mmcif
from boltzgen.data.parse.yaml import load_yaml
from boltzgen.data.data import (
    Atom,
    Bond,
    Chain,
    ChainInfo,
    Coords,
    DesignInfo,
    Ensemble,
    Interface,
    Record,
    Residue,
    Structure,
    StructureInfo,
    Target,
    Token,
    Tokenized,
)
from boltzgen.data.parse.pdb_parser import parse_pdb
from boltzgen.data.tokenize.tokenizer import TokenData
from dataclasses import replace

####################################################################################################
# DATACLASSES
####################################################################################################


@dataclass(frozen=True)
class ParsedAtom:
    """A parsed atom object."""

    name: str
    element: int
    charge: int
    coords: tuple[float, float, float]
    conformer: tuple[float, float, float]
    is_present: bool
    chirality: int


@dataclass(frozen=True)
class ParsedBond:
    """A parsed bond object."""

    atom_1: int
    atom_2: int
    type: int


@dataclass(frozen=True)
class ParsedRDKitBoundsConstraint:
    """A parsed RDKit bounds constraint object."""

    atom_idxs: tuple[int, int]
    is_bond: bool
    is_angle: bool
    upper_bound: float
    lower_bound: float


@dataclass(frozen=True)
class ParsedChiralAtomConstraint:
    """A parsed chiral atom constraint object."""

    atom_idxs: tuple[int, int, int, int]
    is_reference: bool
    is_r: bool


@dataclass(frozen=True)
class ParsedStereoBondConstraint:
    """A parsed stereo bond constraint object."""

    atom_idxs: tuple[int, int, int, int]
    is_check: bool
    is_e: bool


@dataclass(frozen=True)
class ParsedPlanarBondConstraint:
    """A parsed planar bond constraint object."""

    atom_idxs: tuple[int, int, int, int, int, int]


@dataclass(frozen=True)
class ParsedPlanarRing5Constraint:
    """A parsed planar bond constraint object."""

    atom_idxs: tuple[int, int, int, int, int]


@dataclass(frozen=True)
class ParsedPlanarRing6Constraint:
    """A parsed planar bond constraint object."""

    atom_idxs: tuple[int, int, int, int, int, int]


@dataclass(frozen=True)
class ParsedResidue:
    """A parsed residue object."""

    name: str
    type: int
    idx: int
    atoms: list[ParsedAtom]
    bonds: list[ParsedBond]
    orig_idx: Optional[int]
    atom_center: int
    atom_disto: int
    is_standard: bool
    is_present: bool


@dataclass(frozen=True)
class ParsedChain:
    """A parsed chain object."""

    entity: str
    type: int
    residues: list[ParsedResidue]
    res_design_mask: list[bool]
    cyclic_period: int
    sequence: Optional[str] = None
    sampleidx_to_specidx: Optional[np.ndarray] = None
    symmetric_group: int = 0


@dataclass(frozen=True)
class Alignment:
    """A parsed alignment object."""

    query_st: int
    query_en: int
    template_st: int
    template_en: int


####################################################################################################
# HELPERS
####################################################################################################


def compute_3d_conformer(mol: Mol, version: str = "v3") -> bool:
    """Generate 3D coordinates using EKTDG method.

    Taken from `pdbeccdutils.core.component.Component`.

    Parameters
    ----------
    mol: Mol
        The RDKit molecule to process
    version: str, optional
        The ETKDG version, defaults ot v3

    Returns
    -------
    bool
        Whether computation was successful.

    """
    if version == "v3":
        options = AllChem.ETKDGv3()
    elif version == "v2":
        options = AllChem.ETKDGv2()
    else:
        options = AllChem.ETKDGv2()

    options.clearConfs = False
    conf_id = -1

    try:
        conf_id = AllChem.EmbedMolecule(mol, options)

        if conf_id == -1:
            print(
                f"WARNING: RDKit ETKDGv3 failed to generate a conformer for molecule "
                f"{Chem.MolToSmiles(AllChem.RemoveHs(mol))}, so the program will start with random coordinates. "
                f"Note that the performance of the model under this behaviour was not tested."
            )
            options.useRandomCoords = True
            conf_id = AllChem.EmbedMolecule(mol, options)

        AllChem.UFFOptimizeMolecule(mol, confId=conf_id, maxIters=1000)

    except RuntimeError:
        pass  # Force field issue here
    except ValueError:
        pass  # sanitization issue here

    if conf_id != -1:
        conformer = mol.GetConformer(conf_id)
        conformer.SetProp("name", "Computed")
        conformer.SetProp("coord_generation", f"ETKDG{version}")

        return True

    return False


def get_conformer(mol: Mol) -> Conformer:
    """Retrieve an rdkit object for a deemed conformer.

    Inspired by `pdbeccdutils.core.component.Component`.

    Parameters
    ----------
    mol: Mol
        The molecule to process.

    Returns
    -------
    Conformer
        The desired conformer, if any.

    Raises
    ------
    ValueError
        If there are no conformers of the given tyoe.

    """
    # Try using the computed conformer
    for c in mol.GetConformers():
        try:
            if c.GetProp("name") == "Computed":
                return c
        except KeyError:  # noqa: PERF203
            pass

    # Fallback to the ideal coordinates
    for c in mol.GetConformers():
        try:
            if c.GetProp("name") == "Ideal":
                return c
        except KeyError:  # noqa: PERF203
            pass

    # Fallback to boltz2 format
    conf_ids = [int(conf.GetId()) for conf in mol.GetConformers()]
    if len(conf_ids) > 0:
        conf_id = conf_ids[0]
        conformer = mol.GetConformer(conf_id)
        return conformer

    msg = "Conformer does not exist."
    raise ValueError(msg)


def get_mol(ccd: str, mols: dict, moldir: str) -> Mol:
    """Get mol from CCD code.

    Return mol with ccd from mols if it is in mols. Otherwise load it from moldir,
    add it to mols, and return the mol.
    """
    mol = mols.get(ccd)

    if mol is None:
        mol = load_molecules(moldir, [ccd])[ccd]
        mols[ccd] = mol  # cache for future calls

    return mol


####################################################################################################
# PARSING
####################################################################################################

yaml_keys = [
    "full_sequences",
    "source_res_indices",
    "entities",
    "protein",
    "dna",
    "rna",
    "id",
    "sequence",
    "ligand",
    "ccd",
    "secondary_structure",
    "file",
    "path",
    "msa",
    "include",
    "chain",
    "include_proximity",
    "res_index",
    "radius",
    "binding_types",
    "binding",
    "not_binding",
    "structure_groups",
    "group",
    "visibility",
    "design",
    "loop",
    "helix",
    "sheet",
    "design_insertions",
    "insertion",
    "num_residues",
    "fuse",
    "exclude",
    "smiles",
    "cyclic",
    "bonds",
    "bond",
    "atom1",
    "atom2",
    "bondtype",
    "structure_group",
    "constraints",
    "total_len",
    "min",
    "max",
    "reset_res_index",
    "not_design",
    "leaving_atoms",
    "atom",
    "use_assembly",
    "symmetric_group",
    # Per-residue amino acid constraints
    "residue_constraints",
    "position",
    "allowed",
    "disallowed",
]


def parse_ccd_residue(
    name: str,
    ref_mol: Mol,
    res_idx: int,
) -> Optional[ParsedResidue]:
    """Parse an MMCIF ligand.

    First tries to get the SMILES string from the RCSB.
    Then, tries to infer atom ordering using RDKit.

    Parameters
    ----------
    name: str
        The name of the molecule to parse.
    ref_mol: Mol
        The reference molecule to parse.
    res_idx : int
        The residue index.

    Returns
    -------
    ParsedResidue, optional
       The output ParsedResidue, if successful.

    """
    unk_chirality = const.chirality_type_ids[const.unk_chirality_type]

    # Check if this is a single heavy atom CCD residue
    if CalcNumHeavyAtoms(ref_mol) == 1:
        # Remove hydrogens
        ref_mol = AllChem.RemoveHs(ref_mol, sanitize=False)

        pos = (0, 0, 0)
        ref_atom = ref_mol.GetAtoms()[0]
        chirality_type = const.chirality_type_ids.get(
            str(ref_atom.GetChiralTag()), unk_chirality
        )
        atom = ParsedAtom(
            name=ref_atom.GetProp("name"),
            element=ref_atom.GetAtomicNum(),
            charge=ref_atom.GetFormalCharge(),
            coords=pos,
            conformer=(0, 0, 0),
            is_present=True,
            chirality=chirality_type,
        )
        unk_prot_id = const.unk_token_ids["PROTEIN"]
        residue = ParsedResidue(
            name=name,
            type=unk_prot_id,
            atoms=[atom],
            bonds=[],
            idx=res_idx,
            orig_idx=None,
            atom_center=0,  # Placeholder, no center
            atom_disto=0,  # Placeholder, no center
            is_standard=False,
            is_present=True,
        )
        return residue

    # Get reference conformer coordinates
    conformer = get_conformer(ref_mol)

    # Parse each atom in order of the reference mol
    atoms = []
    atom_idx = 0
    idx_map = {}  # Used for bonds later

    for i, atom in enumerate(ref_mol.GetAtoms()):
        # Ignore Hydrogen atoms
        if atom.GetAtomicNum() == 1:
            continue

        # Get atom name, charge, element and reference coordinates
        atom_name = atom.GetProp("name")
        charge = atom.GetFormalCharge()
        element = atom.GetAtomicNum()
        ref_coords = conformer.GetAtomPosition(atom.GetIdx())
        ref_coords = (ref_coords.x, ref_coords.y, ref_coords.z)
        chirality_type = const.chirality_type_ids.get(
            str(atom.GetChiralTag()), unk_chirality
        )

        # Get PDB coordinates, if any
        coords = (0, 0, 0)
        atom_is_present = True

        # Add atom to list
        atoms.append(
            ParsedAtom(
                name=atom_name,
                element=element,
                charge=charge,
                coords=coords,
                conformer=ref_coords,
                is_present=atom_is_present,
                chirality=chirality_type,
            )
        )
        idx_map[i] = atom_idx
        atom_idx += 1  # noqa: SIM113

    # Load bonds
    bonds = []
    unk_bond = const.bond_type_ids[const.unk_bond_type]
    for bond in ref_mol.GetBonds():
        idx_1 = bond.GetBeginAtomIdx()
        idx_2 = bond.GetEndAtomIdx()

        # Skip bonds with atoms ignored
        if (idx_1 not in idx_map) or (idx_2 not in idx_map):
            continue

        idx_1 = idx_map[idx_1]
        idx_2 = idx_map[idx_2]
        start = min(idx_1, idx_2)
        end = max(idx_1, idx_2)
        bond_type = bond.GetBondType().name
        bond_type = const.bond_type_ids.get(bond_type, unk_bond)
        bonds.append(ParsedBond(start, end, bond_type))

    unk_prot_id = const.unk_token_ids["PROTEIN"]
    return ParsedResidue(
        name=name,
        type=unk_prot_id,
        atoms=atoms,
        bonds=bonds,
        idx=res_idx,
        atom_center=0,
        atom_disto=0,
        orig_idx=None,
        is_standard=False,
        is_present=True,
    )


def _sample_lengths_for_total_len(
    segments: list[tuple[int, int, int]],
    min_target: int,
    max_target: float,
) -> list[int]:
    """Uniformly sample one length per (start, end, mult) segment satisfying total_len."""
    min_possible = sum(start * mult for start, _, mult in segments)
    max_possible = sum(end * mult for _, end, mult in segments)
    lo = max(min_possible, int(min_target))
    hi = max_possible if math.isinf(max_target) else min(max_possible, int(max_target))
    if lo > hi:
        raise ValueError(
            f"Unsatisfiable total_len constraint: feasible variable-segment range "
            f"[{min_possible}, {max_possible}] does not intersect required range "
            f"[{min_target}, {max_target}]."
        )
    if not segments:
        return []

    k = len(segments)
    prefix_min = [0] * (k + 1)
    prefix_max = [0] * (k + 1)
    for i, (start, end, mult) in enumerate(segments):
        prefix_min[i + 1] = prefix_min[i] + start * mult
        prefix_max[i + 1] = prefix_max[i] + end * mult

    ways: list[dict[int, int]] = [{} for _ in range(k + 1)]
    ways[k][0] = 1
    for i in range(k - 1, -1, -1):
        start, end, mult = segments[i]
        pmin, pmax = prefix_min[i], prefix_max[i]
        next_ways = ways[i + 1]
        cur_ways: dict[int, int] = {}
        for rem_sum, count in next_ways.items():
            x_lo = max(start, math.ceil((lo - pmax - rem_sum) / mult))
            x_hi = min(end, math.floor((hi - pmin - rem_sum) / mult))
            for x in range(x_lo, x_hi + 1):
                s = rem_sum + x * mult
                cur_ways[s] = cur_ways.get(s, 0) + count
        ways[i] = cur_ways

    valid_totals = [
        (total, count)
        for total, count in ways[0].items()
        if lo <= total <= hi and count > 0
    ]
    if not valid_totals:
        raise ValueError(
            f"Unsatisfiable total_len constraint: no integer combination of segment "
            f"lengths satisfies required range [{min_target}, {max_target}]."
        )

    def _draw_index(upper: int) -> int:
        if upper <= 1:
            return 0
        if upper < (1 << 62):
            return int(np.random.randint(0, upper))
        # Exact arbitrary-precision integer rejection sampling via 30-bit chunks.
        bits = (upper - 1).bit_length()
        n_chunks = (bits + 29) // 30
        top_bits = bits - (n_chunks - 1) * 30
        top_mask = (1 << top_bits) - 1
        while True:
            val = int(np.random.randint(0, 1 << 30)) & top_mask
            for _ in range(n_chunks - 1):
                val = (val << 30) | int(np.random.randint(0, 1 << 30))
            if val < upper:
                return val

    total_count = sum(c for _, c in valid_totals)
    pick = _draw_index(total_count)
    rem = 0
    for total, count in valid_totals:
        if pick < count:
            rem = total
            break
        pick -= count

    chosen: list[int] = []
    for i, (start, end, mult) in enumerate(segments):
        next_ways = ways[i + 1]
        min_next = min(next_ways)
        max_next = max(next_ways)
        x_lo = max(start, math.ceil((rem - max_next) / mult))
        x_hi = min(end, math.floor((rem - min_next) / mult))
        options = [
            (x, next_ways[rem - x * mult])
            for x in range(x_lo, x_hi + 1)
            if (rem - x * mult) in next_ways
        ]
        opt_total = sum(c for _, c in options)
        r = _draw_index(opt_total)
        for x, c in options:
            if r < c:
                chosen.append(x)
                rem -= x * mult
                break
            r -= c
    return chosen


def parse_polymer(
    sequence: list[str],
    raw_sequence: str,
    entity: str,
    chain_type: str,
    components: dict[str, Mol],
    cyclic: bool,
    mol_dir: Path,
    symmetric_group: int = 0,
    sampled_lengths=None,
    recorded_segments: Optional[list[tuple[int, int, int, int]]] = None,
    length_mult: int = 1,
) -> Optional[ParsedChain]:
    """Process a sequence into a chain object.

    Performs alignment of the full sequence to the polymer
    residues. Loads coordinates and masks for the atoms in
    the polymer, following the ordering in const.atom_order.

    Parameters
    ----------
    sequence : list[str]
        The full sequence of the polymer.
    entity : str
        The entity id.
    entity_type : str
        The entity type.
    components : dict[str, Mol]
        The preprocessed PDB components dictionary.

    Returns
    -------
    ParsedChain, optional
        The output chain, if successful.

    Raises
    ------
    ValueError
        If the alignment fails.

    """
    ref_res = set(const.tokens)
    unk_chirality = const.chirality_type_ids[const.unk_chirality_type]

    # Make sequence and distinguish between design and non-design
    seq_processed = []
    res_design_mask = []
    sampleidx_to_specidx = []
    count = 0
    for token in sequence:
        if isinstance(token, str):
            seq_processed.append(token)
            res_design_mask.append(False)
            sampleidx_to_specidx.append(count)
            count += 1
        elif isinstance(token, tuple):
            if len(token) == 1:
                num = start = token[0]
                sampleidx_to_specidx.extend(range(count, count + num))
            elif len(token) == 2:
                start, end = token
                planned = (
                    None if sampled_lengths is None else next(sampled_lengths, None)
                )
                num = (
                    int(planned)
                    if planned is not None
                    else int(np.random.randint(start, end + 1))
                )
                if recorded_segments is not None:
                    recorded_segments.append((start, end, length_mult, num))
                mapping = list(range(count, count + start))
                mapping += [count + start - 1] * (num - start)
                sampleidx_to_specidx.extend(mapping)
            res_design_mask.extend([True] * num)
            seq_processed.extend(["GLY"] * num)
            count += start
        else:
            raise ValueError("Token must be tuple of int or string")
    sampleidx_to_specidx = np.array(sampleidx_to_specidx)

    # Get coordinates and masks
    parsed = []
    for res_idx, res_name in enumerate(seq_processed):
        # Check if modified residue
        # Map MSE to MET
        res_corrected = res_name if res_name != "MSE" else "MET"

        # Handle non-standard residues
        if res_corrected not in ref_res:
            ref_mol = get_mol(res_corrected, components, mol_dir)
            residue = parse_ccd_residue(
                name=res_corrected,
                ref_mol=ref_mol,
                res_idx=res_idx,
            )
            parsed.append(residue)
            continue

        # Load ref residue
        ref_mol = get_mol(res_corrected, components, mol_dir)
        ref_mol = AllChem.RemoveHs(ref_mol, sanitize=False)
        ref_conformer = get_conformer(ref_mol)

        # Only use reference atoms set in constants
        ref_name_to_atom = {a.GetProp("name"): a for a in ref_mol.GetAtoms()}
        ref_atoms = [ref_name_to_atom[a] for a in const.ref_atoms[res_corrected]]

        # Iterate, always in the same order
        atoms: list[ParsedAtom] = []

        for ref_atom in ref_atoms:
            # Get atom name
            atom_name = ref_atom.GetProp("name")
            idx = ref_atom.GetIdx()

            # Get conformer coordinates
            ref_coords = ref_conformer.GetAtomPosition(idx)
            ref_coords = (ref_coords.x, ref_coords.y, ref_coords.z)

            # Set 0 coordinate
            atom_is_present = True
            coords = (0, 0, 0)

            # Add atom to list
            atoms.append(
                ParsedAtom(
                    name=atom_name,
                    element=ref_atom.GetAtomicNum(),
                    charge=ref_atom.GetFormalCharge(),
                    coords=coords,
                    conformer=ref_coords,
                    is_present=atom_is_present,
                    chirality=const.chirality_type_ids.get(
                        str(ref_atom.GetChiralTag()), unk_chirality
                    ),
                )
            )

        atom_center = const.res_to_center_atom_id[res_corrected]
        atom_disto = const.res_to_disto_atom_id[res_corrected]
        parsed.append(
            ParsedResidue(
                name=res_corrected,
                type=const.token_ids[res_corrected],
                atoms=atoms,
                bonds=[],
                idx=res_idx,
                atom_center=atom_center,
                atom_disto=atom_disto,
                is_standard=True,
                is_present=True,
                orig_idx=None,
            )
        )
    if cyclic:
        cyclic_period = len(seq_processed)
    else:
        cyclic_period = 0
    # Return polymer object
    return ParsedChain(
        entity=entity,
        residues=parsed,
        res_design_mask=res_design_mask,
        type=chain_type,
        cyclic_period=cyclic_period,
        sequence=raw_sequence,
        sampleidx_to_specidx=sampleidx_to_specidx,
        symmetric_group=symmetric_group,
    )


# Define helper
def parse_range(ranges, c_start=0, c_end=None):
    ranges = str(ranges)
    if "," in ranges:
        spec_list = ranges.split(",")
    else:
        spec_list = [ranges]

    indices = []
    for spec in spec_list:
        if re.fullmatch(r"\d+", spec):
            # Single number. Convert it from 1 indexed to 0 indexed.
            start = int(spec) - 1
            end = int(spec)
            indices.append(c_start + start)
        elif re.fullmatch(r"\d+\.\.\d+", spec):
            # Range with start and end. Convert the start from 1 indexed to 0 indexed. Leave the end untouched because the specification is inclusive (+1) but 1 indexed (-1).
            start, end = map(int, spec.split(".."))
            start -= 1
            indices += list(range(c_start + start, c_start + end))
        elif re.fullmatch(r"\.\.\d+", spec):
            # Range that is inclusive of the specified end (which is specified in a 1 indexed fashion).
            end = int(spec.replace("..", ""))
            start = 0
            indices += list(range(c_start, c_start + end))
        elif re.fullmatch(r"\d+\.\.", spec):
            assert c_end is not None
            # Range that is inclusive of the specified start (which is specified in a 1 indexed fashion).
            start = int(spec.replace("..", ""))
            start -= 1
            end = c_end - c_start
            indices += list(range(c_start + start, c_end))
        else:
            msg = f"Malformed residue range specification '{spec}' in '{ranges}'."
            raise ValueError(msg)

        if start < 0 or (end <= 0 and not spec.endswith("..")):
            msg = f"There is a 0 in the specified range(s) {ranges}. Residue indices are 1 indexed."
            raise ValueError(msg)

        if c_end is not None and (start >= c_end - c_start or end > c_end - c_start):
            msg = (
                f"Specified range {ranges} is out of bounds: "
                "higher than the length of the chain."
            )
            raise ValueError(msg)
    return indices


def _normalize_aa_spec(aa_spec) -> list[str]:
    """Normalize amino acid specification to a list of individual codes.

    Supports both BoltzGen conventions:
    - String format: "AGS" (concatenated 1-letter codes, consistent with sequence/binding_types)
    - List format: [A, G, S] or [ALA, GLY, SER]

    Parameters
    ----------
    aa_spec : str or list
        Amino acid specification in string or list format

    Returns
    -------
    list[str]
        List of individual amino acid codes
    """
    if isinstance(aa_spec, str):
        # String format: "AGS" -> ["A", "G", "S"]
        # Handle both "AGS" and "ALA" (single 3-letter code)
        aa_spec = aa_spec.strip().upper()
        if len(aa_spec) <= 3 and aa_spec.isalpha():
            # Could be single 3-letter code like "ALA" or 1-3 single letters like "A", "AG", "AGS"
            # Check if it's a valid 3-letter code
            if len(aa_spec) == 3 and aa_spec in ["ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE", "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL"]:
                return [aa_spec]
            # Otherwise treat as concatenated 1-letter codes
            return list(aa_spec)
        else:
            # Longer string: treat as concatenated 1-letter codes
            return list(aa_spec)
    elif isinstance(aa_spec, list):
        # List format: [A, G, S] or [ALA, GLY, SER]
        return [str(x).strip().upper() for x in aa_spec]
    else:
        raise ValueError(f"Invalid amino acid specification: {aa_spec}")


def _convert_aa_names_to_indices(
    aa_names: list,
    canonical_tokens: list[str],
    prot_letter_to_token: dict[str, str],
) -> list[int]:
    """Convert amino acid names (1-letter or 3-letter) to canonical token indices.

    Parameters
    ----------
    aa_names : list
        List of amino acid names (1-letter like 'A' or 3-letter like 'ALA')
    canonical_tokens : list[str]
        List of canonical 3-letter amino acid codes
    prot_letter_to_token : dict[str, str]
        Mapping from 1-letter to 3-letter codes

    Returns
    -------
    list[int]
        List of indices into canonical_tokens
    """
    indices = []
    for name in aa_names:
        name = str(name).strip().upper()
        # Convert 1-letter to 3-letter if needed
        if len(name) == 1:
            if name not in prot_letter_to_token:
                raise ValueError(f"Unknown amino acid code: {name}")
            name = prot_letter_to_token[name]

        # Find index in canonical_tokens
        if name not in canonical_tokens:
            raise ValueError(f"Unknown amino acid: {name}")
        indices.append(canonical_tokens.index(name))

    return indices


def parse_residue_constraints(
    constraints_spec: list,
    chain_length: int,
    canonical_tokens: list[str],
    prot_letter_to_token: dict[str, str],
) -> np.ndarray:
    """Parse residue_constraints into a per-residue constraint mask.

    Parameters
    ----------
    constraints_spec : list
        List of constraint specifications from YAML
    chain_length : int
        Length of the chain (number of residues)
    canonical_tokens : list[str]
        List of canonical 3-letter amino acid codes (20 AAs)
    prot_letter_to_token : dict[str, str]
        Mapping from 1-letter to 3-letter codes

    Returns
    -------
    np.ndarray
        Shape (chain_length, 20) where:
        - 0.0 means allowed
        - 1.0 means disallowed (will be converted to -inf logit bias in model)

    Notes
    -----
    Overlapping constraints use **intersection** semantics: if multiple
    constraints cover the same position, only amino acids allowed by ALL
    of them survive. For example, ``allowed: AG`` at pos 1..10 followed
    by ``allowed: GS`` at pos 5..15 results in only G being allowed at
    positions 5-10 (the intersection of {A,G} and {G,S}).
    """
    num_aa = len(canonical_tokens)  # Should be 20
    constraint_mask = np.zeros((chain_length, num_aa), dtype=np.float32)

    for constraint in constraints_spec:
        # Parse position(s)
        position_spec = constraint.get("position")
        if position_spec is None:
            raise ValueError("residue_constraints: 'position' is required")

        # Use parse_range to handle single positions and ranges (1-indexed)
        positions = parse_range(str(position_spec), c_start=0, c_end=chain_length)

        # Validate positions are within bounds
        for pos in positions:
            if pos < 0 or pos >= chain_length:
                raise ValueError(
                    f"Position {pos + 1} is out of bounds for chain of length {chain_length}"
                )

        # Parse amino acid specification
        allowed = constraint.get("allowed", None)
        disallowed = constraint.get("disallowed", None)

        # Validate: cannot have both allowed and disallowed
        if allowed is not None and disallowed is not None:
            raise ValueError(
                f"Position {position_spec}: cannot specify both 'allowed' and 'disallowed'"
            )

        if allowed is None and disallowed is None:
            raise ValueError(
                f"Position {position_spec}: must specify either 'allowed' or 'disallowed'"
            )

        if allowed is not None:
            # Whitelist mode: block all except specified AAs
            # Uses np.maximum to accumulate with existing constraints (intersection semantics):
            # if a position already has constraints, only AAs allowed by BOTH survive.
            aa_list = _normalize_aa_spec(allowed)
            if len(aa_list) == 0:
                raise ValueError(
                    f"Position {position_spec}: 'allowed' cannot be empty"
                )
            aa_indices = _convert_aa_names_to_indices(
                aa_list, canonical_tokens, prot_letter_to_token
            )
            new_block = np.ones(num_aa, dtype=np.float32)
            for idx in aa_indices:
                new_block[idx] = 0.0
            for pos in positions:
                constraint_mask[pos, :] = np.maximum(constraint_mask[pos, :], new_block)

        elif disallowed is not None:
            # Blacklist mode: only block specified
            # Normalize input: supports both "CM" (string) and [C, M] (list)
            aa_list = _normalize_aa_spec(disallowed)
            aa_indices = _convert_aa_names_to_indices(
                aa_list, canonical_tokens, prot_letter_to_token
            )
            for pos in positions:
                for idx in aa_indices:
                    constraint_mask[pos, idx] = 1.0  # Block specified

    return constraint_mask


def parse_entity(
    item,
    mols,
    mol_dir,
    ligand_id,
    is_msa_custom,
    is_msa_auto,
    sampled_lengths=None,
    recorded_segments: Optional[list[tuple[int, int, int, int]]] = None,
):
    extra_mols: dict[str, Mol] = {}
    parsed_chains: dict[str, ParsedChain] = {}
    res_bind_type: list[int] = []
    ss_type: list[int] = []
    chain_to_msa: dict[str, str] = {}
    # Get entity type and sequence
    entity_type = next(iter(item.keys())).lower()

    # Ensure all the items share the same msa
    msa = -1
    if entity_type == "protein":
        designed = bool(re.search(r"\d", str(item[entity_type]["sequence"])))
        if designed:
            # Get the msa, default to -1, meaning no msa.
            msa = item[entity_type].get("msa", -1)
            if (msa is None) or (msa == ""):
                msa = -1
        else:
            # Get the msa, default to 0, meaning auto-generated
            msa = item[entity_type].get("msa", 0)
            if (msa is None) or (msa == ""):
                msa = 0

        # Check if all MSAs are the same within the same entity
        item_msa = item[entity_type].get("msa", 0)
        if (item_msa is None) or (item_msa == ""):
            item_msa = 0

        if item_msa != msa and not designed:
            msg = "All proteins with the same sequence must share the same MSA!"
            raise ValueError(msg)

        # Set the MSA, warn if passed in single-sequence mode
        if msa == "empty":
            msa = -1
            msg = (
                "Found explicit empty MSA for some proteins, will run "
                "these in single sequence mode."
            )
            print(msg)

        if msa not in (0, -1):
            is_msa_custom = True
        elif msa == 0:
            is_msa_auto = True

    # Parse a polymer
    if entity_type in {"protein", "dna", "rna"}:
        # Get token map
        if entity_type == "rna":
            token_map = const.rna_letter_to_token
        elif entity_type == "dna":
            token_map = const.dna_letter_to_token
        elif entity_type == "protein":
            token_map = const.prot_letter_to_token
        else:
            msg = f"Unknown polymer type: {entity_type}"
            raise ValueError(msg)

        # Get polymer info
        chain_type = const.chain_type_ids[entity_type.upper()]
        unk_token = const.unk_token[entity_type.upper()]

        # Extract sequence
        raw_seq = str(item[entity_type]["sequence"])

        # Convert sequence to standard and design tokens
        seq = []
        parts = re.split(r",\s*", raw_seq)  # split by comma (optional whitespace after)
        for part in parts:
            # If a part is empty (e.g., from "1,,2"), skip it.
            if not part:
                continue
            tokens = re.findall(r"\d+\.\.\d+|\d+|[a-zA-Z]", part)
            for token in tokens:
                if re.fullmatch(r"\d+\.\.\d+", token):  # Case 2: range
                    start, end = map(int, token.split(".."))
                    seq.append((start, end))
                elif re.fullmatch(r"\d+", token):  # Case 1: single number
                    seq.append((int(token),))
                else:  # Case 3: characters
                    seq.extend([token_map.get(c, unk_token) for c in token])

        # Apply modifications
        for mod in item[entity_type].get("modifications", []):
            code = mod["ccd"].upper()
            idx = mod["position"] - 1  # 1-indexed
            seq[idx] = code

        cyclic = item[entity_type].get("cyclic", False)
        symmetric_group = item[entity_type].get("symmetric_group", 0)
        if symmetric_group is None:
            symmetric_group = 0

        # Parse a polymer
        ids_spec = item[entity_type]["id"]
        length_mult = 1 if isinstance(ids_spec, str) else len(ids_spec)
        parsed_chain = parse_polymer(
            sequence=seq,
            raw_sequence=raw_seq,
            entity=0,
            chain_type=chain_type,
            components=mols,
            cyclic=cyclic,
            mol_dir=mol_dir,
            symmetric_group=symmetric_group,
            sampled_lengths=sampled_lengths,
            recorded_segments=recorded_segments,
            length_mult=length_mult,
        )

    # Parse a non-polymer
    elif (entity_type == "ligand") and "ccd" in (item[entity_type]):
        symmetric_group = item[entity_type].get("symmetric_group", 0)
        if symmetric_group is None:
            symmetric_group = 0
        seq = item[entity_type]["ccd"]
        if isinstance(seq, str):
            seq = [seq]

        residues = []
        for res_idx, code in enumerate(seq):
            code = code.upper()
            # Get mol
            ref_mol = get_mol(code, mols, mol_dir)

            # Parse residue
            residue = parse_ccd_residue(
                name=code,
                ref_mol=ref_mol,
                res_idx=res_idx,
            )
            residues.append(residue)

        # Create multi ligand chain
        parsed_chain = ParsedChain(
            entity=0,
            residues=residues,
            res_design_mask=[False] * len(residues),
            type=const.chain_type_ids["NONPOLYMER"],
            cyclic_period=0,
            sequence=None,
            symmetric_group=symmetric_group,
        )

        assert not item[entity_type].get("cyclic", False), (
            "Cyclic flag is not supported for ligands"
        )

    elif (entity_type == "ligand") and ("smiles" in item[entity_type]):
        symmetric_group = item[entity_type].get("symmetric_group", 0)
        if symmetric_group is None:
            symmetric_group = 0
        seq = item[entity_type]["smiles"]
        mol = AllChem.MolFromSmiles(seq)
        if mol is None:
            msg = f"Failed to parse SMILES: {seq}"
            raise ValueError(msg)
        mol = AllChem.AddHs(mol)
        element_counts = defaultdict(int)
        for i, atom in enumerate(mol.GetAtoms()):
            symbol = atom.GetSymbol().upper()
            element_counts[symbol] += 1
            atom_name = f"{symbol}{element_counts[symbol]}"
            if len(atom_name) > 4:
                raise ValueError(
                    f"{seq} has an atom with a name longer than 4 characters: {atom_name}"
                )
            atom.SetProp("name", atom_name)
        success = compute_3d_conformer(mol)

        if not success:
            msg = f"Failed to compute 3D conformer for {seq}"
            raise ValueError(msg)

        mol_no_h = AllChem.RemoveHs(mol)
        extra_mols[f"LIG{ligand_id}"] = mol_no_h

        residue = parse_ccd_residue(
            name=f"LIG{ligand_id}",
            ref_mol=mol,
            res_idx=0,
        )
        ligand_id += 1
        parsed_chain = ParsedChain(
            entity=0,
            residues=[residue],
            res_design_mask=[False],
            type=const.chain_type_ids["NONPOLYMER"],
            cyclic_period=0,
            sequence=None,
            symmetric_group=symmetric_group,
        )

        assert not item[entity_type].get("cyclic", False), (
            "Cyclic flag is not supported for ligands"
        )
    elif entity_type == "file":
        pass
    else:
        msg = f"Invalid entity type: {entity_type}"
        raise ValueError(msg)
    # Parse binding site specification
    num = len(parsed_chain.residues)

    entry = item[entity_type]
    binding_spec = entry.get("binding_types", None)
    ids = item[entity_type]["id"]
    num_chains = 1 if isinstance(ids, str) else len(ids)
    for _ in range(num_chains):
        if binding_spec is not None:
            if isinstance(binding_spec, str):
                for char in binding_spec:
                    if char.lower() == "u":
                        res_bind_type.append(const.binding_type_ids["UNSPECIFIED"])
                    elif char.lower() == "b":
                        res_bind_type.append(const.binding_type_ids["BINDING"])
                    elif char.lower() == "n":
                        res_bind_type.append(const.binding_type_ids["NOT_BINDING"])
                    else:
                        msg = f"Invalid binding_type '{char}' in: {binding_spec}"
                        raise ValueError(msg)

                # Fill missing specification with unspecified
                if len(binding_spec) < num:
                    num_missing = num - len(binding_spec)
                    res_bind_type.extend(
                        [const.binding_type_ids["UNSPECIFIED"]] * num_missing
                    )
                if len(binding_spec) > num:
                    msg = f"Misspecified bingin_types {binding_spec} which is shorter than the sequence."
                    raise ValueError(msg)
            else:
                types = np.ones(num) * const.binding_type_ids["UNSPECIFIED"]
                if "binding" in binding_spec:
                    indices = parse_range(binding_spec["binding"], 0, num)
                    types[indices] = const.binding_type_ids["BINDING"]

                if "not_binding" in binding_spec:
                    indices = parse_range(binding_spec["not_binding"], 0, num)
                    types[indices] = const.binding_type_ids["NOT_BINDING"]
                res_bind_type.extend(types.tolist())
        else:
            res_bind_type.extend([const.binding_type_ids["UNSPECIFIED"]] * num)

    # Parse ss conditioning specification
    entry = item[entity_type]
    ss_spec = entry.get("secondary_structure", None)
    ids = item[entity_type]["id"]
    num_chains = 1 if isinstance(ids, str) else len(ids)
    for _ in range(num_chains):
        if ss_spec is not None:
            if isinstance(ss_spec, str):
                for char in ss_spec:
                    if char.lower() == "u":
                        ss_type.append(const.ss_type_ids["UNSPECIFIED"])
                    elif char.lower() == "l":
                        ss_type.append(const.ss_type_ids["LOOP"])
                    elif char.lower() == "h":
                        ss_type.append(const.ss_type_ids["HELIX"])
                    elif char.lower() == "s":
                        ss_type.append(const.ss_type_ids["SHEET"])
                    else:
                        msg = f"Invalid secondary_structure '{char}' in: {ss_spec}"
                        raise ValueError(msg)

                # Fill missing specification with unspecified
                if len(ss_spec) < num:
                    num_missing = num - len(ss_spec)
                    ss_type.extend([const.ss_type_ids["UNSPECIFIED"]] * num_missing)
                if len(ss_spec) > num:
                    msg = f"Misspecified secondary_structure {ss_spec} which is shorter than the sequence."
                    raise ValueError(msg)
            else:
                types = np.ones(num) * const.ss_type_ids["UNSPECIFIED"]
                if "loop" in ss_spec:
                    indices = parse_range(ss_spec["loop"], 0, num)
                    types[indices] = const.ss_type_ids["LOOP"]
                if "helix" in ss_spec:
                    indices = parse_range(ss_spec["helix"], 0, num)
                    types[indices] = const.ss_type_ids["HELIX"]
                if "sheet" in ss_spec:
                    indices = parse_range(ss_spec["sheet"], 0, num)
                    types[indices] = const.ss_type_ids["SHEET"]
                ss_type.extend(types.tolist())
        else:
            ss_type.extend([const.ss_type_ids["UNSPECIFIED"]] * num)

    # Parse residue_constraints for per-residue amino acid restrictions
    entry = item[entity_type]
    constraints_spec = entry.get("residue_constraints", None)
    ids = item[entity_type]["id"]
    num_chains = 1 if isinstance(ids, str) else len(ids)
    res_aa_constraint_list = []
    for _ in range(num_chains):
        if constraints_spec is not None and entity_type == "protein":
            res_aa_constraints = parse_residue_constraints(
                constraints_spec,
                chain_length=num,
                canonical_tokens=const.canonical_tokens,
                prot_letter_to_token=const.prot_letter_to_token,
            )
        else:
            # No constraints: all 20 amino acids allowed (zeros)
            res_aa_constraints = np.zeros((num, len(const.canonical_tokens)), dtype=np.float32)
        res_aa_constraint_list.append(res_aa_constraints)

    # Concatenate constraint masks for all chain copies
    if res_aa_constraint_list:
        res_aa_constraint_mask = np.concatenate(res_aa_constraint_list, axis=0)
    else:
        res_aa_constraint_mask = np.zeros((0, len(const.canonical_tokens)), dtype=np.float32)

    # Add as many parsed_chains as provided ids
    if entity_type in {"protein", "dna", "rna", "ligand"}:
        ids = item[entity_type]["id"]
        if isinstance(ids, str):
            ids = [ids]
        for chain_name in ids:
            parsed_chains[chain_name] = parsed_chain
            chain_to_msa[chain_name] = msa
    fuse = item[entity_type].get("fuse", None)
    fuse_info = {}
    if fuse is not None:
        fuse_info["target_id"] = fuse
        fuse_info["fuse"] = True
    else:
        fuse_info["fuse"] = False
    if is_msa_custom and is_msa_auto:
        msg = "Cannot mix custom and auto-generated MSAs in the same input!"
        raise ValueError(msg)

    return (
        extra_mols,
        parsed_chains,
        res_bind_type,
        ss_type,
        chain_to_msa,
        fuse_info,
        ligand_id,
        res_aa_constraint_mask,
    )


def parse_redesign_schema(
    schema: dict,
    tokenized: Tokenized,
) -> Target:
    """parse a redesign schema"""
    key = next(iter(schema["restrictions"].keys()))
    if key not in ["not_design", "design"]:
        msg = f"Invalid key: {key}"
        raise ValueError(msg)
    new_design_mask = [False] * len(tokenized.tokens)
    for item in schema["restrictions"][key]:
        # initialize binders to be all designed or num designed
        for token in tokenized.tokens:
            if (
                tokenized.structure.chains[token["asym_id"]]["name"]
                == item["chain"]["binder"]
            ):
                new_design_mask[token["token_idx"]] = key == "not_design"
    for item in schema["restrictions"][key]:
        id = item["chain"]["id"]
        c_start = tokenized.structure.chains[
            np.where(tokenized.structure.chains["name"] == id)
        ][0]["res_idx"].item()
        c_end = (
            c_start
            + tokenized.structure.chains[
                np.where(tokenized.structure.chains["name"] == id)
            ][0]["res_num"].item()
        )
        indicies = parse_range(item["chain"]["res_index"], c_start, c_end)
        token_indices = []
        for idx in range(len(tokenized.tokens)):
            if tokenized.token_to_res[idx] in indicies:
                token_indices.append(idx)
        radius = item["chain"]["within_proximity"]
        undesign_idx = []
        for token in tokenized.tokens:
            for idx in token_indices:
                if (
                    cdist(
                        np.array([token["center_coords"]]),
                        np.array([tokenized.tokens["center_coords"][idx]]),
                    )[0][0]
                    < radius
                    and tokenized.structure.chains[token["asym_id"]]["name"]
                    == item["chain"]["binder"]
                ):
                    undesign_idx.append(token["token_idx"])
                    new_design_mask[token["token_idx"]] = key == "design"
    new_design_mask = np.array(new_design_mask, dtype=bool)
    return new_design_mask


def parse_redesign_yaml(
    path: Path,
    tokenized: Tokenized,
) -> Target:
    """parse a design mask override yaml file"""
    with path.open("r") as file:
        if path.suffix in {".yaml", ".yml"}:
            data = load_yaml(file)
        else:
            raise ValueError(f"Unsupported file type: {str(path)}")
    target = parse_redesign_schema(data, tokenized)

    return target


####################################################################################################
# YAML PARSER WRAPPER (with caches)
####################################################################################################


class YamlDesignParser:
    def __init__(
        self,
        mol_dir: Path | str,
    ) -> None:
        self.mol_dir = Path(mol_dir)
        self._struct_cache: dict[tuple[Path, bool], Structure] = {}
        self._once_keys: set[str] = set()

    def parse_yaml(
        self,
        path: Path,
        mols: dict[str, Mol],
        mol_dir: Path,
    ) -> Target:
        """Parse a Boltz input yaml / json."""
        with path.open("r") as file:
            if path.suffix in {".yaml", ".yml"}:
                data = load_yaml(file)
            elif path.suffix == ".pdb":
                data = parse_pdb(file)
            else:
                raise ValueError(f"Unsupported file type: {str(path)}")

        name = path.stem
        target = self.parse_boltzgen_schema(
            name, data, mols, mol_dir, base_file_path=path.parent
        )
        return target

    def log_once(self, msg: str):
        """Print *msg* exactly once per *training job* (only on rank-0 if DDP)."""
        try:
            import torch.distributed as _dist

            if _dist.is_available() and _dist.is_initialized():
                is_rank0 = _dist.get_rank() == 0
            else:
                is_rank0 = True
        except Exception:
            is_rank0 = True
        if is_rank0 and msg not in self._once_keys:
            print(msg)
            self._once_keys.add(msg)

    def parse_boltzgen_schema(
        self,
        name: str,
        schema: dict,
        mols: Mapping[str, Mol],
        mol_dir: Optional[Path] = None,
        base_file_path: Optional[Path] = None,
    ) -> Target:
        """Parse a Boltz input yaml / json.
        See examples/design_spec_refactored.yaml for the schema.
        """

        # Check validity of yaml file
        for forbidden_key in ["res_idx", "residue_idx", "residue_index"]:
            if forbidden_key in str(schema):
                raise ValueError(
                    f"Found {forbidden_key} in yaml. Did you mean 'res_index'?"
                )

        invalid_keys = set()

        def recursive_check(data):
            if isinstance(data, dict):
                for key, value in data.items():
                    if key not in yaml_keys:
                        invalid_keys.add(key)
                    recursive_check(value)
            elif isinstance(data, list):
                for item in data:
                    recursive_check(item)

        recursive_check(schema)
        if len(invalid_keys) > 0:
            msg = f"Found invalid keys in yaml file: {invalid_keys}.\nValid keys are: {yaml_keys}"
            raise ValueError(msg)

        # Disable rdkit warnings
        blocker = rdBase.BlockLogs()  # noqa: F841

        # First group items that have the same type, sequence and modifications
        items_to_group = {}
        file_path_count = {}
        items_list = []
        for item in schema["entities"]:
            # Get entity type
            entity_type = next(iter(item.keys())).lower()
            if entity_type not in {
                "protein",
                "dna",
                "rna",
                "ligand",
                "file",
            }:
                msg = f"Invalid entity type: {entity_type}"
                raise ValueError(msg)

            # Get sequence
            if entity_type in {"protein", "dna", "rna"}:
                seq = str(item[entity_type]["sequence"])
            elif entity_type == "ligand":
                assert "smiles" in item[entity_type] or "ccd" in item[entity_type]
                assert (
                    "smiles" not in item[entity_type] or "ccd" not in item[entity_type]
                )
                if "smiles" in item[entity_type]:
                    seq = str(item[entity_type]["smiles"])
                else:
                    seq = str(item[entity_type]["ccd"])
            elif entity_type == "file":
                identifier = str(item["file"]["path"])
                file_path_count[identifier] = file_path_count.get(identifier, 0) + 1
                seq = identifier + str(file_path_count[identifier])
            items_list.append(item)
            items_to_group.setdefault((entity_type, seq), []).append(item)

            # Create tables

        protein_chains = set()

        covalents = []
        constraints = schema.get("constraints") or []
        has_total_len = False
        min_len = 0
        max_len = float("inf")
        for constraint in constraints:
            if isinstance(constraint, dict) and "total_len" in constraint:
                has_total_len = True
                total_len = constraint["total_len"]
                if "min" in total_len:
                    min_len = max(min_len, total_len["min"])
                if "max" in total_len:
                    max_len = min(max_len, total_len["max"])
        if has_total_len and min_len > max_len:
            raise ValueError(
                f"Unsatisfiable total_len constraint: min={min_len} > max={max_len}"
            )

        # Convert parsed chains to tables
        max_total_len_attempts = 10000
        has_file_entity = any(
            next(iter(item.keys())).lower() == "file" for item in items_list
        )
        attempts = 0
        planned_lengths = None
        while True:
            attempts += 1
            recorded_segments: Optional[list[tuple[int, int, int, int]]] = (
                [] if (has_total_len and planned_lengths is None) else None
            )
            # The accumulator has no chains; explicit zero-length entities may
            # still be named fusion targets later in the specification.
            data = replace(
                Structure.empty_protein(0),
                chains=np.array([], dtype=Chain),
                mask=np.array([], dtype=bool),
            )
            source_context = {"version": 1, "chains": []}

            chain_to_idx = {}

            # Keep a mapping of (chain_name, residue_idx, atom_name) to atom_idx
            atom_idx_map = {}
            total_renaming = {}
            extra_mols = {}
            res_bind_type = []
            ss_type = []
            chain_to_msa = {}

            is_msa_custom = False
            is_msa_auto = False
            all_parsed_chains: dict[str, ParsedChain] = {}
            ligand_id = 1
            structure_groups = np.array([], dtype=np.int32)
            res_design_mask = np.array([], dtype=bool)
            res_bind_type = np.array([], dtype=np.int32)
            ss_type = np.array([], dtype=np.int32)
            res_aa_constraint_mask = np.zeros((0, len(const.canonical_tokens)), dtype=np.float32)
            chain_to_msa = {}

            for item in items_list:
                renaming = {}
                incoming_atom_idx_map = {}
                local_atom_idx_map = {}
                sym_id = 0
                entity_type = next(iter(item.keys())).lower()
                if entity_type != "file":
                    atom_idx = 0
                    res_idx = 0
                    asym_id = 0
                    atom_data = []
                    bond_data = []
                    res_data = []
                    chain_data = []
                    new_res_design_mask = []
                    (
                        new_extra_mols,
                        parsed_chains,
                        new_res_bind_type,
                        new_ss_type,
                        entity_chain_to_msa,
                        fuse_info,
                        ligand_id,
                        new_res_aa_constraint_mask,
                    ) = parse_entity(
                        item,
                        mols,
                        mol_dir,
                        ligand_id,
                        is_msa_custom,
                        is_msa_auto,
                        sampled_lengths=planned_lengths,
                        recorded_segments=recorded_segments,
                    )

                    extra_mols.update(new_extra_mols)
                    res_bind_type = np.concatenate([res_bind_type, new_res_bind_type])
                    ss_type = np.concatenate([ss_type, new_ss_type])
                    res_aa_constraint_mask = np.concatenate([res_aa_constraint_mask, new_res_aa_constraint_mask], axis=0)
                    for asym_id, (chain_name, chain) in enumerate(
                        parsed_chains.items()
                    ):
                        # Compute number of atoms and residues
                        res_num = len(chain.residues)
                        atom_num = sum(len(res.atoms) for res in chain.residues)

                        # Extend res_design_mask
                        new_res_design_mask.extend(chain.res_design_mask)

                        # Save protein chains for later
                        if chain.type == const.chain_type_ids["PROTEIN"]:
                            protein_chains.add(chain_name)

                        # Find all copies of this chain in the assembly
                        chain_data.append(
                            (
                                chain_name,
                                chain.type,
                                0,
                                sym_id,
                                asym_id,
                                atom_idx,
                                atom_num,
                                res_idx,
                                res_num,
                                chain.cyclic_period,
                                chain.symmetric_group,
                            )
                        )
                        chain_to_idx[chain_name] = asym_id
                        sym_id += 1

                        # Add residue, atom, bond, data
                        for res in chain.residues:
                            atom_center = atom_idx + res.atom_center
                            atom_disto = atom_idx + res.atom_disto
                            res_data.append(
                                (
                                    res.name,
                                    res.type,
                                    res.idx,
                                    atom_idx,
                                    len(res.atoms),
                                    atom_center,
                                    atom_disto,
                                    res.is_standard,
                                    res.is_present,
                                )
                            )

                            for bond in res.bonds:
                                atom_1 = atom_idx + bond.atom_1
                                atom_2 = atom_idx + bond.atom_2
                                bond_data.append(
                                    (
                                        asym_id,
                                        asym_id,
                                        res_idx,
                                        res_idx,
                                        atom_1,
                                        atom_2,
                                        bond.type,
                                    )
                                )

                            for atom in res.atoms:
                                # Add atom to map
                                incoming_atom_idx_map[(chain_name, res.idx, atom.name)] = (
                                    len(data.chains) + asym_id,
                                    data.residues.shape[0] + res_idx,
                                    data.atoms.shape[0] + atom_idx,
                                )
                                local_atom_idx_map[(chain_name, res.idx, atom.name)] = (
                                    asym_id,
                                    res_idx,
                                    atom_idx,
                                )

                                # Add atom to data
                                atom_data.append(
                                    (
                                        atom.name,
                                        atom.element,
                                        atom.charge,
                                        atom.coords,
                                        atom.conformer,
                                        atom.is_present,
                                        atom.chirality,
                                    )
                                )
                                atom_idx += 1
                            res_idx += 1
                        if chain.cyclic_period > 0:
                            bond_data.append(
                                (
                                    asym_id,
                                    asym_id,
                                    local_atom_idx_map[(chain_name, 0, "N")][1],
                                    local_atom_idx_map[
                                        (chain_name, chain.cyclic_period - 1, "C")
                                    ][1],
                                    local_atom_idx_map[(chain_name, 0, "N")][2],
                                    local_atom_idx_map[
                                        (chain_name, chain.cyclic_period - 1, "C")
                                    ][2],
                                    const.bond_type_ids["COVALENT"],
                                )
                            )

                    new_res_design_mask = np.array(new_res_design_mask)
                    residues = np.array(res_data, dtype=Residue)
                    chains = np.array(chain_data, dtype=Chain)
                    interfaces = np.array([], dtype=Interface)
                    mask = np.ones(len(chain_data), dtype=bool)
                    atom_data = [(a[0], a[3], a[5], 0.0, 1.0) for a in atom_data]
                    atoms = np.array(atom_data, dtype=Atom)
                    bonds = np.array(bond_data, dtype=Bond)
                    coords = [(x,) for x in atoms["coords"]]
                    coords = np.array(coords, Coords)
                    ensemble = np.array([(0, len(coords))], dtype=Ensemble)
                    new_data = Structure(
                        atoms=atoms,
                        bonds=bonds,
                        residues=residues,
                        chains=chains,
                        interfaces=interfaces,
                        mask=mask,
                        coords=coords,
                        ensemble=ensemble,
                    )
                    incoming_context = source_context_utils.from_structure(new_data)
                    new_structure_groups = np.zeros(
                        len(new_data.residues), dtype=np.int32
                    )
                    structure_groups = np.concatenate(
                        [structure_groups, new_structure_groups]
                    )
                    res_design_mask = np.concatenate(
                        [res_design_mask, new_res_design_mask]
                    )
                    if fuse_info["fuse"]:
                        donor_name = str(new_data.chains[0]["name"])
                        if (
                            donor_name in all_parsed_chains
                            or donor_name in data.chains["name"]
                            or donor_name in total_renaming
                        ):
                            raise ValueError(
                                f"Fused donor chain {donor_name} has an ambiguous alias; "
                                "use a unique donor id."
                            )
                        source_context = source_context_utils.merge(
                            source_context,
                            incoming_context,
                            data,
                            fuse_info["target_id"],
                        )
                        data = Structure.fuse(
                            data, new_data, fuse_info["target_id"], res_reindex=True
                        )
                        msg = f"fused chain{fuse_info['target_id']} with chain{new_data.chains[0]['name']}"
                        self.log_once(msg)
                    else:
                        source_context = source_context_utils.merge(
                            source_context, incoming_context, data, None
                        )
                        data, renaming = Structure.concatenate(
                            data, new_data, return_renaming=True
                        )
                        total_renaming.update(renaming)
                        if len(renaming) > 0:
                            msg = f"\nChain ids in non-file sequence conflict with existing chain ids. Renaming them {renaming}."
                            self.log_once(msg)
                    new_chain_to_msa = {}
                    for chain_id, msa in entity_chain_to_msa.items():
                        renamed_id = renaming.get(chain_id, chain_id)
                        if renamed_id in chain_to_msa:
                            raise ValueError(
                                f"Chain {renamed_id} conflicts with an existing chain or fused donor alias; "
                                "use unique input chain ids."
                            )
                        new_chain_to_msa[renamed_id] = msa
                    chain_to_msa.update(new_chain_to_msa)
                else:
                    path = item["file"]["path"]
                    (
                        new_data,
                        new_groups,
                        new_design_mask,
                        fbind_types,
                        fss_type,
                        file_chain_to_msa,
                        file_chain_symmetric_group,
                        fuse_info,
                        new_extra_mols,
                        file_msa_flag,
                        ligand_id,
                        incoming_context,
                    ) = self.parse_file(item, mols, mol_dir, ligand_id, base_file_path)
                    # Apply symmetric_group to chains from file
                    for chain_id, sym_group in file_chain_symmetric_group.items():
                        chain_mask = new_data.chains["name"] == chain_id
                        new_data.chains["symmetric_group"][chain_mask] = sym_group
                    if fuse_info["fuse"]:
                        if fuse_info["target_id"] in total_renaming.keys():
                            fuse_info["target_id"] = total_renaming[
                                fuse_info["target_id"]
                            ]
                        source_context = source_context_utils.merge(
                            source_context, incoming_context, data, fuse_info["target_id"]
                        )
                        data = Structure.fuse(
                            data, new_data, fuse_info["target_id"], res_reindex=True
                        )
                        msg = f"\nFused chain{fuse_info['target_id']} with chain{new_data.chains[0]['name']}."
                        self.log_once(msg)
                    else:
                        source_context = source_context_utils.merge(
                            source_context, incoming_context, data, None
                        )
                        data, renaming = Structure.concatenate(
                            data, new_data, return_renaming=True
                        )
                        total_renaming.update(renaming)
                    structure_groups = np.concatenate([structure_groups, new_groups])
                    res_design_mask = np.concatenate([res_design_mask, new_design_mask])
                    res_bind_type = np.concatenate([res_bind_type, fbind_types])
                    ss_type = np.concatenate([ss_type, fss_type])
                    # File entities have no residue constraints — pad with zeros (all AAs allowed)
                    file_constraint_mask = np.zeros((len(new_design_mask), len(const.canonical_tokens)), dtype=np.float32)
                    res_aa_constraint_mask = np.concatenate([res_aa_constraint_mask, file_constraint_mask], axis=0)
                    extra_mols.update(new_extra_mols)
                    if len(renaming) > 0:
                        msg = f"\nChain ids conflict with existing chain ids. Renaming with {renaming}. This is for the structure from '{path}'."
                        self.log_once(msg)
                    new_chain_to_msa = {}
                    for chain_id, msa in file_chain_to_msa.items():
                        renamed_id = renaming.get(chain_id, chain_id)
                        if renamed_id in chain_to_msa:
                            raise ValueError(
                                f"Chain {renamed_id} conflicts with an existing chain or fused donor alias; "
                                "use unique input chain ids."
                            )
                        new_chain_to_msa[renamed_id] = msa
                    chain_to_msa.update(new_chain_to_msa)
                    # Update chain_to_msa dictionary. Set defaults given by file_msa_flag for proteins. Insert -1 (no msa) for {dna, rna, ligand}.
                    for chain in data.chains:
                        chain_id = chain["name"].item()
                        if chain_id not in chain_to_msa:
                            if chain["mol_type"] == const.chain_type_ids["PROTEIN"]:
                                chain_to_msa[chain_id] = file_msa_flag
                            else:
                                chain_to_msa[chain_id] = -1
                if fuse_info["fuse"]:
                    # Structure.fuse inserts after the target chain, while each
                    # parser branch initially appends the donor's metadata.
                    fused_chain_idx = np.flatnonzero(
                        data.chains["name"] == fuse_info["target_id"]
                    ).item()
                    fused_chain = data.chains[fused_chain_idx]
                    donor_count = len(new_data.residues)
                    old_count = len(data.residues) - donor_count
                    boundary = int(
                        fused_chain["res_idx"] + fused_chain["res_num"]
                    ) - donor_count
                    order = np.concatenate([
                        np.arange(boundary),
                        np.arange(old_count, len(data.residues)),
                        np.arange(boundary, old_count),
                    ])
                    structure_groups = structure_groups[order]
                    res_design_mask = res_design_mask[order]
                    res_bind_type = res_bind_type[order]
                    ss_type = ss_type[order]
                    res_aa_constraint_mask = res_aa_constraint_mask[order]
                    # Existing endpoints move when the donor is inserted into
                    # an earlier chain. Incoming endpoints use donor-local offsets.
                    atom_count = len(new_data.atoms)
                    atom_boundary = int(
                        fused_chain["atom_idx"] + fused_chain["atom_num"]
                    ) - atom_count
                    for key, endpoint in atom_idx_map.items():
                        chain_index, residue_index, atom_index = endpoint
                        atom_idx_map[key] = (
                            chain_index,
                            residue_index + (donor_count if residue_index >= boundary else 0),
                            atom_index + (atom_count if atom_index >= atom_boundary else 0),
                        )
                    for key, (_, local_residue, local_atom) in local_atom_idx_map.items():
                        incoming_atom_idx_map[key] = (
                            fused_chain_idx,
                            boundary + local_residue,
                            atom_boundary + local_atom,
                        )
                if not fuse_info["fuse"]:
                    for chain_name in new_data.chains["name"]:
                        final_name = renaming.get(chain_name, chain_name)
                        if final_name in all_parsed_chains:
                            raise ValueError(
                                f"Chain {final_name} conflicts with a fused donor alias; "
                                "use unique input chain ids."
                            )
                if entity_type != "file":
                    # Register only after renaming, so an incoming duplicate
                    # cannot overwrite an earlier chain's sampling or atom map.
                    for chain_name, parsed_chain in parsed_chains.items():
                        final_name = renaming.get(chain_name, chain_name)
                        all_parsed_chains[final_name] = parsed_chain
                    for (chain_name, residue_index, atom_name), endpoint in incoming_atom_idx_map.items():
                        final_name = renaming.get(chain_name, chain_name)
                        atom_idx_map[(final_name, residue_index, atom_name)] = endpoint
            if not has_total_len or (
                len(res_bind_type) >= min_len and len(res_bind_type) <= max_len
            ):
                break
            if attempts >= max_total_len_attempts:
                raise ValueError(
                    f"Failed to satisfy total_len constraint [{min_len}, {max_len}] "
                    f"after {max_total_len_attempts} attempts."
                )
            if planned_lengths is not None:
                # A file entity's random insertion or path draw shifted the total
                # away from the planned target; clear the plan and resample cleanly.
                planned_lengths = None
                continue
            if recorded_segments is not None:
                # Sample exact conditionally-feasible polymer lengths via DP so tight
                # constraints succeed directly. Only fail immediately when no file
                # entity can contribute unmodeled length variability (e.g. insertions).
                variable_sum = sum(mult * x for _, _, mult, x in recorded_segments)
                fixed_len = len(res_bind_type) - variable_sum
                if recorded_segments or not has_file_entity:
                    try:
                        chosen_lengths = _sample_lengths_for_total_len(
                            [(start, end, mult) for start, end, mult, _ in recorded_segments],
                            min_target=min_len - fixed_len,
                            max_target=max_len - fixed_len,
                        )
                    except ValueError:
                        if not has_file_entity:
                            raise
                        planned_lengths = None
                    else:
                        planned_lengths = iter(chosen_lengths)
                continue

        atom_idx_map_upper: dict[tuple[str, int, str], Optional[tuple[int, int, int]]] = {}
        for (c_name, r_idx, a_name), ep in atom_idx_map.items():
            upper_key = (c_name, r_idx, str(a_name).upper())
            if upper_key in atom_idx_map_upper:
                atom_idx_map_upper[upper_key] = None  # ambiguous across case variants
            else:
                atom_idx_map_upper[upper_key] = ep

        def resolve_atom(selection) -> tuple[int, int, int]:
            """Resolve one input selection to global chain, residue and atom indices."""
            chain_name, residue_number, atom_name = selection
            # Preserve the existing single-step alias rule. Recursing can select
            # a later unrelated chain when a generated name is reused as input.
            chain_name = total_renaming.get(chain_name, chain_name)
            residue_index = residue_number - 1
            parsed_chain = all_parsed_chains.get(chain_name)
            if parsed_chain is not None:
                if parsed_chain.sampleidx_to_specidx is not None:
                    matches = np.flatnonzero(
                        parsed_chain.sampleidx_to_specidx == residue_index
                    )
                    if len(matches) == 0:
                        raise ValueError(f"Residue in atom selection {selection} does not exist.")
                    # Expanded variable-length slots share a specification index.
                    # Constraints use the first match, as in minimum-length input.
                    residue_index = int(matches[0])
                endpoint = atom_idx_map.get((chain_name, residue_index, atom_name))
                if endpoint is None:
                    endpoint = atom_idx_map_upper.get(
                        (chain_name, residue_index, str(atom_name).upper())
                    )
                if endpoint is None:
                    raise ValueError(f"Atom selection {selection} does not exist.")
                return endpoint

            matches = np.flatnonzero(data.chains["name"] == chain_name)
            if len(matches) != 1:
                raise ValueError(f"Chain {chain_name} in atom selection {selection} does not exist.")
            chain_index = int(matches[0])
            chain = data.chains[chain_index]
            residues = data.residues[chain["res_idx"] : chain["res_idx"] + chain["res_num"]]
            matches = np.flatnonzero(residues["res_idx"] == residue_index)
            if len(matches) != 1:
                raise ValueError(f"Residue in atom selection {selection} does not exist.")
            residue_index = int(chain["res_idx"]) + int(matches[0])
            residue = data.residues[residue_index]
            atoms = data.atoms[residue["atom_idx"] : residue["atom_idx"] + residue["atom_num"]]
            matches = np.flatnonzero(atoms["name"] == atom_name)
            if len(matches) == 0:
                matches = np.flatnonzero(
                    np.char.upper(atoms["name"]) == str(atom_name).upper()
                )
            if len(matches) != 1:
                raise ValueError(f"Atom selection {selection} does not exist.")
            return chain_index, residue_index, int(residue["atom_idx"]) + int(matches[0])

        # Bonds and leaving atoms must use the same chain and residue mapping.
        for constraint in constraints:
            if "bond" in constraint:
                bond = constraint["bond"]
                if "atom1" not in bond or "atom2" not in bond:
                    raise ValueError("Bond constraint was not properly specified")
                c1, r1, a1 = resolve_atom(bond["atom1"])
                c2, r2, a2 = resolve_atom(bond["atom2"])
                covalents.append((c1, c2, r1, r2, a1, a2))

        covalents = [(*c, const.bond_type_ids["COVALENT"]) for c in covalents]
        covalents = np.array(covalents, dtype=Bond)
        data = replace(data, bonds=np.concatenate([data.bonds, covalents]))

        for leaving_atom in schema.get("leaving_atoms", []):
            chain_index, residue_index, atom_index = resolve_atom(leaving_atom["atom"])
            data.atoms["is_present"][atom_index] = False
            chain = data.chains[chain_index]
            residue_offset = residue_index - int(chain["res_idx"])
            context_entry = source_context["chains"][chain_index]
            context_entry.setdefault("omitted_atoms", []).append(
                [context_entry["indices"][residue_offset], leaving_atom["atom"][2]]
            )

        # Create metadata
        struct_info = StructureInfo(num_chains=len(data.chains))
        chain_infos = []
        for chain in data.chains:
            chain_info = ChainInfo(
                chain_id=int(chain["asym_id"]),
                chain_name=chain["name"],
                mol_type=int(chain["mol_type"]),
                cluster_id=-1,
                msa_id=chain_to_msa[chain["name"]],
                num_residues=int(chain["res_num"]),
                valid=True,
                entity_id=int(chain["entity_id"]),
            )
            chain_infos.append(chain_info)

        record = Record(
            id=name,
            structure=struct_info,
            chains=chain_infos,
            interfaces=[],
        )

        design_info = DesignInfo(
            res_design_mask=res_design_mask,
            res_structure_groups=structure_groups,
            res_binding_type=res_bind_type,
            res_ss_types=ss_type,
            res_aa_constraint_mask=res_aa_constraint_mask,
        )
        DesignInfo.is_valid(design_info)

        return Target(
            record=record,
            structure=data,
            design_info=design_info,
            extra_mols=extra_mols,
            source_context=source_context,
        )

    def parse_file(self, item, mols, mol_dir, ligand_id, base_file_path=Path(".")):
        extra_mols: dict[str, Mol] = {}

        file = item["file"]

        # Check if file points to another yaml file. If so, then use the contents of that other yaml file
        path = file["path"]
        if isinstance(path, list) or Path(path).suffix in {".yaml", ".yml"}:
            if isinstance(path, list):
                path = random.choice(path)

            resolved_path = (base_file_path / path).resolve()
            with resolved_path.open("r") as f:
                file = load_yaml(f)
                base_file_path = resolved_path.parent

        # Extract values of file
        path = (base_file_path / Path(file["path"])).resolve()
        use_assembly = file.get("use_assembly", False)  # dont use assembly by default
        include = file.get("include", "all")  # include all by default
        include_proximity = file.get("include_proximity", None)
        exclude = file.get("exclude", None)
        structure_spec = file.get("structure_groups", None)
        design = file.get("design", None)
        add_cyclization = file.get("add_cyclization", None)
        reset_res_index = file.get("reset_res_index", None)
        not_design = file.get("not_design", None)
        file_msa_flag = file.get("msa", 0)  # default to automatic MSA generation
        if (file_msa_flag is None) or (file_msa_flag == ""):
            file_msa_flag = 0
        design_insertions = file.get("design_insertions", None)
        fuse = file.get("fuse", None)
        binding_types = file.get("binding_types", None)
        secondary_structure = file.get("secondary_structure", None)

        if isinstance(include, list):
            for list_element in include:
                chain = list_element["chain"]
                if "id" not in chain:
                    msg = f"Misspecified chain in include with missing 'id' for file with path {path}."
                    raise ValueError(msg)
                chain_id = chain["id"]
                if "smiles" in chain:
                    mol = AllChem.MolFromSmiles(chain["smiles"])
                    if mol is None:
                        msg = f"Failed to parse SMILES: {chain['smiles']}"
                        raise ValueError(msg)
                    mol = AllChem.AddHs(mol)
                    element_counts = defaultdict(int)
                    for i, atom in enumerate(mol.GetAtoms()):
                        symbol = atom.GetSymbol()
                        element_counts[symbol] += 1
                        atom_name = f"{symbol.upper()}{element_counts[symbol]}"
                        atom.SetProp("name", atom_name)
                    mols[f"LIG{ligand_id}"] = mol

                    success = compute_3d_conformer(mol)

                    if not success:
                        msg = f"Failed to compute 3D conformer for given smiles string"
                        raise ValueError(msg)
                    extra_mols[f"LIG{ligand_id}"] = mol
                    ligand_id += 1

        # Get structure
        cache_key = (path.resolve(), use_assembly)
        cached = self._struct_cache.get(cache_key)

        if cached is not None:
            parsed = deepcopy(cached)
        else:
            if path.suffix == ".pdb":
                parsed = parse_pdb(
                    path,
                    mols=mols,
                    moldir=mol_dir,
                    use_assembly=use_assembly,
                )
            else:
                parsed = parse_mmcif(
                    path,
                    mols=mols,
                    moldir=mol_dir,
                    use_assembly=use_assembly,
                )
            self._struct_cache[cache_key] = deepcopy(parsed)

        structure = parsed.data
        # YAML design operations use the reference model. Select it before
        # cropping or combining files so later models cannot replace other atoms.
        if len(structure.ensemble) > 1:
            ensemble = structure.ensemble[:1].copy()
            start = ensemble["atom_coord_idx"][0]
            count = ensemble["atom_num"][0]
            assert count == len(structure.atoms)
            ensemble["atom_coord_idx"] = 0
            structure = replace(
                structure,
                coords=structure.coords[start : start + count].copy(),
                ensemble=ensemble,
            )
        source_context = source_context_utils.from_file(
            structure, path, file.get("full_sequences")
        )
        num_res = len(structure.residues)

        # Construct include mask from include entries
        file_chain_to_msa = {}
        file_chain_symmetric_group = {}
        if isinstance(include, str):
            if include == "all":
                include_mask = np.ones(num_res)
            else:
                msg = f"Include has to be a list or 'all' to include everything in the file."
                raise ValueError(msg)
        elif isinstance(include, list):
            include_mask = np.zeros(num_res)
            for list_element in include:
                chain = list_element["chain"]
                if "id" not in chain:
                    msg = f"Misspecified chain in include with missing 'id' for file with path {path}."
                    raise ValueError(msg)
                chain_id = chain["id"]

                if chain_id not in structure.chains["name"]:
                    msg = f"Specified chain id {chain_id} not in file {path}."
                    raise ValueError(msg)

                if "msa" in chain:
                    file_chain_to_msa[chain_id] = chain["msa"]
                if "symmetric_group" in chain:
                    file_chain_symmetric_group[chain_id] = chain["symmetric_group"]
                data_chain = structure.chains[structure.chains["name"] == chain_id]

                c_start = data_chain["res_idx"].item()
                c_end = c_start + data_chain["res_num"].item()

                # Set include_mask values to 1
                if "res_index" not in chain:
                    include_mask[c_start:c_end] = 1
                else:
                    indices = parse_range(chain["res_index"], c_start, c_end)
                    include_mask[indices] = 1
        else:
            msg = "Include entry has to be a list of chains or 'all'."
            raise ValueError(msg)

        proximity_mask = np.ones(num_res)
        if include_proximity is not None:
            proximity_mask = np.zeros(num_res)
            resolved_centers = np.array(
                [
                    bool(r["is_present"])
                    and int(r["atom_center"]) >= 0
                    and bool(structure.atoms[r["atom_center"]]["is_present"])
                    for r in structure.residues
                ],
                dtype=bool,
            )
            coords = np.array(
                [
                    structure.atoms[r["atom_center"]]["coords"]
                    if int(r["atom_center"]) >= 0
                    else np.zeros(3, dtype=np.float32)
                    for r in structure.residues
                ],
                dtype=np.float64,
            )

            for list_element in include_proximity:
                chain = list_element["chain"]
                if "id" not in chain:
                    msg = f"Misspecified chain in include_proximity with missing 'id' for file with path {path}."
                    raise ValueError(msg)
                if "radius" not in chain:
                    msg = f"Misspecified chain in include_proximity with missing 'radius' for file with path {path}."
                    raise ValueError(msg)
                chain_id = chain["id"]
                radius = chain["radius"]
                if chain_id not in structure.chains["name"]:
                    msg = f"Specified chain id {chain_id} not in file {path}."
                    raise ValueError(msg)

                data_chain = structure.chains[structure.chains["name"] == chain_id]
                c_start = data_chain["res_idx"].item()
                c_end = c_start + data_chain["res_num"].item()

                proximity_spec_mask = np.zeros(num_res, dtype=bool)
                if "res_index" not in chain:
                    proximity_spec_mask[c_start:c_end] = True
                else:
                    indices = parse_range(chain["res_index"], c_start, c_end)
                    proximity_spec_mask[indices] = True

                valid_queries = proximity_spec_mask & resolved_centers
                if not np.any(valid_queries):
                    continue
                queries = coords[valid_queries]

                distances = cdist(coords, queries)
                dist_mask = (distances < radius).any(axis=-1) & resolved_centers
                proximity_mask += dist_mask
        include_mask *= proximity_mask

        # Build exclude mask
        exclude_mask = np.ones(num_res)
        if exclude is not None:
            for list_element in exclude:
                chain = list_element["chain"]
                if "id" not in chain:
                    msg = f"Misspecified chain in exclude with missing 'id' for file with path {path}."
                    raise ValueError(msg)
                chain_id = chain["id"]
                if chain_id not in structure.chains["name"]:
                    msg = f"Specified chain id {chain_id} not in file {path}."
                    raise ValueError(msg)

                data_chain = structure.chains[structure.chains["name"] == chain_id]
                c_start = data_chain["res_idx"].item()
                c_end = c_start + data_chain["res_num"].item()

                # Set exclude_mask values to 0
                if "res_index" not in chain:
                    exclude_mask[c_start:c_end] = 0
                else:
                    indices = parse_range(chain["res_index"], c_start, c_end)
                    exclude_mask[indices] = 0
        include_mask = (include_mask * exclude_mask).astype(bool)

        # Construct missing_mask to remove leading and trailing unresolved residues for every chain.
        missing_mask = []
        for chain in structure.chains:
            chain_start = chain["res_idx"]
            chain_end = chain["res_idx"] + chain["res_num"]
            chain_include_mask = include_mask[chain_start:chain_end]
            if chain_include_mask.sum() == 0:
                # Just append ones for the whole chain if the chain is not even included. This will leave the include_mask unaffected.
                missing_mask.append(np.ones(chain["res_num"], dtype=bool))
            else:
                # Make missing_mask of trailing and leading residues in the included part of the chain
                chain_res = structure.residues[chain_start:chain_end]
                included_res = chain_res[chain_include_mask]
                is_present = included_res["is_present"]
                included_missing_mask = np.zeros_like(is_present, dtype=bool)
                if is_present.any():
                    first_true = np.argmax(is_present)
                    last_true = len(is_present) - 1 - np.argmax(is_present[::-1])
                    included_missing_mask[first_true : last_true + 1] = True

                # Print a message if there are any trailing or leading missing residues.
                if (~included_missing_mask).sum() > 0:
                    if included_missing_mask.sum() == 0:
                        msg = f"\nThere are no resolved residues for chain {chain['name']} in {str(path)}. We are removing the chain."
                    else:
                        leading = ",".join(map(str, included_res[:first_true]["name"]))
                        trailing = ",".join(
                            map(str, included_res[last_true + 1 :]["name"])
                        )
                        msg = (
                            f"\nRemoving leading and/or trailing unresolved residues from included part of chain {chain['name']} in {path}.\n"
                            f"  Leading unresolved:  {leading}\n"
                            f"  Trailing unresolved: {trailing}"
                        )
                    self.log_once(msg)

                # insert the missing mask of the included part of the chain into the missing mask of the whole chain
                chain_missing_mask = np.ones(chain["res_num"], dtype=bool)
                chain_missing_mask[chain_include_mask] = included_missing_mask
                missing_mask.append(chain_missing_mask)
        missing_mask = np.concatenate(missing_mask)
        include_mask *= missing_mask

        # Get structure groups
        new_groups = np.zeros(num_res)
        if structure_spec is None or structure_spec == "all" or structure_spec == 1:
            new_groups = np.ones(num_res)
        else:
            for list_element in structure_spec:
                group = list_element["group"]
                if "id" not in group:
                    msg = f"Misspecified group in structure_groups with missing 'id' for file with path {path}."
                    raise ValueError(msg)
                if "visibility" not in group:
                    msg = f"Misspecified group in structure_groups with missing 'visibility' for file with path {path}."
                    raise ValueError(msg)
                chain_id = group["id"]

                # Handle the "all" case where all chains are set to the requested visibility
                if chain_id == "all":
                    new_groups = np.full(num_res, group["visibility"])
                    continue

                if chain_id not in structure.chains["name"]:
                    msg = f"Specified chain id {chain_id} not in file {path}."
                    raise ValueError(msg)

                data_chain = structure.chains[structure.chains["name"] == chain_id]
                c_start = data_chain["res_idx"].item()
                c_end = c_start + data_chain["res_num"].item()
                visibility = group["visibility"]

                # Set structure group values to the correct visibility
                if "res_index" not in group:
                    new_groups[c_start:c_end] = visibility
                else:
                    indices = parse_range(group["res_index"], c_start, c_end)
                    new_groups[indices] = visibility

        # Get design mask for file
        new_design_mask = np.zeros(num_res)
        if design is not None:
            for list_element in design:
                chain = list_element["chain"]
                if "id" not in chain:
                    msg = f"Misspecified chain in design with missing 'id' for file with path {path}."
                    raise ValueError(msg)
                chain_id = chain["id"]

                # Handle the "all" case where all chains are set to be designed
                if chain_id == "all":
                    # TODO: handle case where users specify non-protein residues to be designed.
                    new_design_mask = np.ones(num_res)
                    continue

                if chain_id not in structure.chains["name"]:
                    msg = f"Specified chain id {chain_id} not in file {path}."
                    raise ValueError(msg)

                data_chain = structure.chains[structure.chains["name"] == chain_id]
                c_start = data_chain["res_idx"].item()
                c_end = c_start + data_chain["res_num"].item()

                # Set values
                if "res_index" not in chain:
                    new_design_mask[c_start:c_end] = 1
                else:
                    indices = parse_range(chain["res_index"], c_start, c_end)
                    new_design_mask[indices] = 1

        # Get modification mask to turn previous design regions into non-design regions
        new_design_mask_mod = np.ones(num_res)
        if not_design is not None:
            for list_element in not_design:
                chain = list_element["chain"]
                if "id" not in chain:
                    msg = f"Misspecified chain in not_design with missing 'id' for file with path {path}."
                    raise ValueError(msg)
                chain_id = chain["id"]

                if chain_id not in structure.chains["name"]:
                    msg = f"Specified chain id {chain_id} not in file {path}."
                    raise ValueError(msg)

                data_chain = structure.chains[structure.chains["name"] == chain_id]
                c_start = data_chain["res_idx"].item()
                c_end = c_start + data_chain["res_num"].item()

                # Set values
                if "res_index" not in chain:
                    new_design_mask_mod[c_start:c_end] = 0
                else:
                    indices = parse_range(chain["res_index"], c_start, c_end)
                    new_design_mask_mod[indices] = 0
        new_design_mask = (new_design_mask * new_design_mask_mod).astype(bool)

        # Get file's binding types called fbind_types
        fbind_types = np.ones(num_res) * const.binding_type_ids["UNSPECIFIED"]
        fbind_types = fbind_types.astype(np.int32)
        if binding_types is not None:
            for list_element in binding_types:
                chain = list_element["chain"]
                if "id" not in chain:
                    msg = f"Misspecified chain in binding_types with missing 'id' for file with path {path}."
                    raise ValueError(msg)
                chain_id = chain["id"]

                if chain_id not in structure.chains["name"]:
                    msg = f"Specified chain id {chain_id} not in file {path}."
                    raise ValueError(msg)

                data_chain = structure.chains[structure.chains["name"] == chain_id]
                c_start = data_chain["res_idx"].item()
                c_end = c_start + data_chain["res_num"].item()

                # Set values
                if "binding" in chain:
                    binding = chain["binding"]
                    if binding == "all":
                        fbind_types[c_start:c_end] = const.binding_type_ids["BINDING"]
                    else:
                        indices = parse_range(binding, c_start, c_end)
                        fbind_types[indices] = const.binding_type_ids["BINDING"]
                if "not_binding" in chain:
                    not_binding = chain["not_binding"]
                    if not_binding == "all":
                        fbind_types[c_start:c_end] = const.binding_type_ids[
                            "NOT_BINDING"
                        ]
                    else:
                        indices = parse_range(not_binding, c_start, c_end)
                        fbind_types[indices] = const.binding_type_ids["NOT_BINDING"]

        # Get file's secondary structure types called fss_types
        fss_type = np.ones(num_res) * const.ss_type_ids["UNSPECIFIED"]
        fss_type = fss_type.astype(np.int32)
        if secondary_structure is not None:
            for list_element in secondary_structure:
                chain = list_element["chain"]
                if "id" not in chain:
                    msg = f"Misspecified chain in secondary_structure with missing 'id' for file with path {path}."
                    raise ValueError(msg)
                chain_id = chain["id"]

                if chain_id not in structure.chains["name"]:
                    msg = f"Specified chain id {chain_id} not in file {path}."
                    raise ValueError(msg)

                data_chain = structure.chains[structure.chains["name"] == chain_id]
                c_start = data_chain["res_idx"].item()
                c_end = c_start + data_chain["res_num"].item()

                # Set values
                if "loop" in chain:
                    loop = chain["loop"]
                    if loop == "all":
                        fss_type[c_start:c_end] = const.ss_type_ids["LOOP"]
                    else:
                        indices = parse_range(loop, c_start, c_end)
                        fss_type[indices] = const.ss_type_ids["LOOP"]
                if "helix" in chain:
                    helix = chain["helix"]
                    if helix == "all":
                        fss_type[c_start:c_end] = const.ss_type_ids["HELIX"]
                    else:
                        indices = parse_range(helix, c_start, c_end)
                        fss_type[indices] = const.ss_type_ids["HELIX"]
                if "sheet" in chain:
                    sheet = chain["sheet"]
                    if sheet == "all":
                        fss_type[c_start:c_end] = const.ss_type_ids["SHEET"]
                    else:
                        indices = parse_range(sheet, c_start, c_end)
                        fss_type[indices] = const.ss_type_ids["SHEET"]

        # Parse and apply design insertions
        replacement_labels = source_context_utils.replacement_labels(
            structure, ~exclude_mask.astype(bool), new_design_mask
        )
        replaced_mask = np.zeros(num_res, dtype=bool)
        if design_insertions is not None:
            inserted_positions = defaultdict(list)
            # Group insertions by (symmetric_group, res_index) to coordinate variable lengths
            symmetric_length_cache = {}  # (sym_group, res_index) -> sampled_length

            for list_element in design_insertions:
                insertion = list_element["insertion"]
                if "id" not in insertion:
                    msg = f"Misspecified insertion in design_insertions with missing 'id' for file with path {path}."
                    raise ValueError(msg)
                if "res_index" not in insertion:
                    msg = f"Misspecified insertion in design_insertions with missing 'res_index' for file with path {path}."
                    raise ValueError(msg)
                chain_id = insertion["id"]
                original_index = insertion["res_index"] - 1
                res_index = original_index + sum(
                    count for position, count in inserted_positions[chain_id]
                    if position <= original_index
                )
                ss_insert_type = insertion.get("secondary_structure", "UNSPECIFIED")

                num_residues_spec = insertion["num_residues"]
                num_residues_range = parse_range(num_residues_spec)

                # Check if this chain has a symmetric_group
                chain_sym_group = file_chain_symmetric_group.get(chain_id, 0)

                # If chain has symmetric_group > 0, coordinate length with other symmetric chains
                if chain_sym_group > 0:
                    cache_key = (chain_sym_group, original_index, str(num_residues_spec))
                    if cache_key in symmetric_length_cache:
                        num_residues = symmetric_length_cache[cache_key]
                    else:
                        num_residues = np.random.choice(num_residues_range).item()
                        symmetric_length_cache[cache_key] = num_residues
                else:
                    num_residues = np.random.choice(num_residues_range).item()

                # We add +1 because the parse_range function is usually used for indexing where we then convert the 1 based inputs to 0 indexing
                num_residues += 1
                inserted_positions[chain_id].append((original_index, num_residues))

                if chain_id not in structure.chains["name"]:
                    msg = f"Specified chain id {chain_id} not in file {path}."
                    raise ValueError(msg)

                target_chain = structure.chains[structure.chains["name"] == chain_id]
                res_insert_idx = target_chain["res_idx"] + res_index

                # An insertion anywhere inside an eligible exclusion replaces
                # that whole original interval. Inserted residues have no label,
                # so later insertions cannot turn a crop into another interval.
                if 0 <= res_index < target_chain["res_num"].item():
                    label = replacement_labels[res_insert_idx].item()
                    if label >= 0:
                        replaced_mask |= replacement_labels == label

                # Insert into structure
                source_context_utils.insert(
                    source_context, chain_id, res_index, num_residues
                )
                structure = Structure.insert(
                    structure, chain_id, res_idx=res_index, num_residues=num_residues
                )

                # Insert into design specifications
                include_mask = np.insert(
                    include_mask, res_insert_idx, np.ones(num_residues)
                )
                replacement_labels = np.insert(
                    replacement_labels, res_insert_idx, np.full(num_residues, -1)
                )
                replaced_mask = np.insert(
                    replaced_mask, res_insert_idx, np.zeros(num_residues, dtype=bool)
                )
                new_groups = np.insert(
                    new_groups, res_insert_idx, np.zeros(num_residues)
                )
                new_design_mask = np.insert(
                    new_design_mask, res_insert_idx, np.ones(num_residues)
                )
                fbind_types = np.insert(
                    fbind_types,
                    res_insert_idx,
                    np.ones(num_residues) * const.binding_type_ids["UNSPECIFIED"],
                )
                fss_type = np.insert(
                    fss_type,
                    res_insert_idx,
                    np.ones(num_residues) * const.ss_type_ids[ss_insert_type],
                )

        source_context = source_context_utils.select(
            source_context, structure, include_mask.astype(bool),
            replaced=replaced_mask,
        )

        # Apply mask to new structure groups. Update structure_groups by concatenating existing and new one
        new_groups = new_groups[include_mask].astype(np.int32)

        # Apply mask to new design_mask. Update design by concatenating existing and new one.
        new_design_mask = new_design_mask[include_mask]

        # Apply mask to new binding_types. Update binding_types by concatenating existing and new one.
        fbind_types = fbind_types[include_mask].astype(np.int32)

        # Apply mask to new ss_type. Update ss_type by concatenating existing and new one.
        fss_type = fss_type[include_mask].astype(np.int32)

        # Apply mask to structrue
        if not include_mask.any():
            msg = f"No residues remain after applying selections to {path}."
            raise ValueError(msg)
        if not all(include_mask):
            new_structure = Structure.extract_residues(
                structure, include_mask.astype(bool), res_reindex=False
            )
        else:
            new_structure = structure

        # Handle cyclizations
        if add_cyclization is not None:
            additional_bonds = []
            for list_element in add_cyclization:
                chain = list_element["chain"]
                if "id" not in chain:
                    msg = f"Misspecified chain in add_cyclization with missing 'id' for file with path {path}."
                    raise ValueError(msg)
                chain_id = chain["id"]
                chain_idx = np.where(chain_id == new_structure.chains["name"])[0].item()
                struct_chain = new_structure.chains[chain_idx]
                num_res = struct_chain["res_num"].item()
                new_structure.chains[chain_idx]["cyclic_period"] = num_res
                chain_res_idx = struct_chain["res_idx"].item()

                # Get atom indices
                res1 = new_structure.residues[chain_res_idx]
                res2 = new_structure.residues[chain_res_idx + num_res - 1]
                atoms1 = new_structure.atoms[
                    res1["atom_idx"] : res1["atom_idx"] + res1["atom_num"]
                ]
                atoms2 = new_structure.atoms[
                    res2["atom_idx"] : res2["atom_idx"] + res2["atom_num"]
                ]
                assert "N" in atoms1["name"]
                assert "C" in atoms2["name"]
                idx_in_res1 = np.where(atoms1["name"] == "N")[0].item()
                idx_in_res2 = np.where(atoms2["name"] == "C")[0].item()
                atom_idx1 = res1["atom_idx"] + idx_in_res1
                atom_idx2 = res2["atom_idx"] + idx_in_res2

                # Make new bond
                additional_bonds.append(
                    (
                        struct_chain["asym_id"].item(),
                        struct_chain["asym_id"].item(),
                        chain_res_idx,
                        chain_res_idx + num_res - 1,
                        atom_idx1,
                        atom_idx2,
                        const.bond_type_ids["COVALENT"],
                    )
                )
            additional_bonds = np.array(additional_bonds, dtype=Bond)
            new_bonds = np.concatenate([new_structure.bonds, additional_bonds])
            new_structure = replace(new_structure, bonds=new_bonds)

        # Reset residue indices of chains where it is desired
        if reset_res_index is not None:
            for list_element in reset_res_index:
                chain = list_element["chain"]
                if "id" not in chain:
                    msg = f"Misspecified chain in reset_res_index with missing 'id' for file with path {path}."
                    raise ValueError(msg)
                chain_id = chain["id"]
                if chain_id not in structure.chains["name"]:
                    msg = f"Specified chain id {chain_id} not in file {path}."
                    raise ValueError(msg)
                if chain_id not in new_structure.chains["name"]:
                    continue
                chain_idx = np.where(chain_id == new_structure.chains["name"])[0].item()
                struct_chain = new_structure.chains[chain_idx]
                new_structure.residues[
                    struct_chain["res_idx"] : struct_chain["res_idx"]
                    + struct_chain["res_num"]
                ]["res_idx"] = np.arange(struct_chain["res_num"])

        # perform fusion or concatenation
        fuse_info = {}
        if fuse is not None:
            fuse_info["target_id"] = file["fuse"]
            fuse_info["fuse"] = True
        else:
            fuse_info["fuse"] = False

        retained_chains = set(new_structure.chains["name"])
        file_chain_to_msa = {
            chain_id: msa
            for chain_id, msa in file_chain_to_msa.items()
            if chain_id in retained_chains
        }
        file_chain_symmetric_group = {
            chain_id: group
            for chain_id, group in file_chain_symmetric_group.items()
            if chain_id in retained_chains
        }

        return (
            new_structure,
            new_groups,
            new_design_mask,
            fbind_types,
            fss_type,
            file_chain_to_msa,
            file_chain_symmetric_group,
            fuse_info,
            extra_mols,
            file_msa_flag,
            ligand_id,
            source_context,
        )
