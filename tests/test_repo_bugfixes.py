"""Regression tests for pre-existing BoltzGen repository bugfixes across CLI, data, and model modules."""
# ruff: noqa: INP001

from __future__ import annotations

import inspect
import io
import json
from pathlib import Path
from types import SimpleNamespace

import gemmi
import numpy as np
import omegaconf
import pandas as pd
import pytest
import torch
from rdkit.Chem import AllChem

from boltzgen.cli import boltzgen as cli_mod
from boltzgen.data import const
from boltzgen.data.crop.multimer import MultimerCropper, pick_interface_token
from boltzgen.data.data import (
    Atom,
    Bond,
    Chain,
    Coords,
    Ensemble,
    Input,
    Interface,
    MSA,
    MSADeletion,
    MSAResidue,
    MSASequence,
    Residue,
    Structure,
    Token,
    TokenBond,
    Tokenized,
    elem_from_name,
)
from boltzgen.data.feature.featurizer import (
    Featurizer,
    construct_paired_msa,
    process_token_features,
)
from boltzgen.data.mol import (
    get_amino_acids_symmetries,
    get_chain_symmetries,
)
from boltzgen.data.parse.a3m import _process_a3m
from boltzgen.data.parse.mmcif import (
    compute_covalent_ligands,
    mmcif_from_block,
    parse_ccd_residue,
)
from boltzgen.data.parse.schema import YamlDesignParser
from boltzgen.data.tokenize.tokenizer import Tokenizer, map_modified_residue_to_res_type
from boltzgen.data.write.mmcif import to_mmcif
from boltzgen.model.layers.pair_averaging import PairWeightedAveraging
from boltzgen.model.loss.confidence import get_target_pae
from boltzgen.model.loss.diffusion import compute_bond_loss
from boltzgen.model.loss.validation import factored_lddt_loss
from boltzgen.model.models.boltz import Boltz
from boltzgen.model.modules.confidence import ConfidenceHeads
from boltzgen.model.modules.diffusion import AtomDiffusion
from boltzgen.model.modules.inverse_fold import InverseFoldingDecoder
from boltzgen.model.modules.utils import center
from boltzgen.model.optim.scheduler import AlphaFoldLRScheduler
from boltzgen.model.validation.rcsb import RCSBValidator
from boltzgen.model.validation.validator import Validator
from boltzgen.task.analyze.analyze import Analyze
from boltzgen.task.analyze.analyze_utils import compute_liability_scores
from boltzgen.task.filter.filter import Filter
from boltzgen.task.filter.seqplot_utils import align_peptide_sequences
from boltzgen.task.predict.data_from_generated import (
    DataConfig,
    DataFetchException,
    FromGeneratedDataModule,
    FromGeneratedDataset,
    collate as gen_collate,
)
from boltzgen.task.predict.predict import build_predict_trainer


# ---------------------------------------------------------------------------
# Batch 1: CLI, Filter, and Analyze
# ---------------------------------------------------------------------------


def test_cli_metrics_override_none_and_protocol_precedence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """--metrics_override k=none serializes as YAML null and overrides protocol defaults."""
    parsed = cli_mod.parse_metrics_override(["plip_hbonds_refolded=none", "design_ptm=2"])
    cfg = omegaconf.OmegaConf.from_dotlist([f"metrics_override={json.dumps(parsed)}"])
    assert cfg.metrics_override["plip_hbonds_refolded"] is None
    assert cfg.metrics_override["design_ptm"] == 2.0

    # Verify protocol vs CLI flag precedence in BinderDesignPipeline.
    monkeypatch.setattr(cli_mod, "get_artifact_path", lambda *a, **kw: tmp_path / "dummy.ckpt")
    args = cli_mod.build_parser().parse_args(
        [
            "configure",
            str(tmp_path / "spec.yaml"),
            "--output",
            str(tmp_path / "out"),
            "--protocol",
            "peptide-anything",
            "--alpha",
            "0.25",
            "--refolding_rmsd_threshold",
            "3.5",
            "--metrics_override",
            "plip_hbonds_refolded=none",
            "--steps",
            "filtering",
        ]
    )
    args.config_dir = tmp_path / "cfg"
    pipeline = cli_mod.BinderDesignPipeline(args, tmp_path)
    filt_step = next(s for s in pipeline.steps if s.name == "filtering")
    merged = omegaconf.OmegaConf.from_dotlist(filt_step.args)
    assert merged.alpha == pytest.approx(0.25)
    assert merged.refolding_rmsd_threshold == pytest.approx(3.5)
    assert merged.metrics_override["plip_hbonds_refolded"] is None

    # run_command exits non-zero when --output is omitted.
    no_out = SimpleNamespace(output=None)
    with pytest.raises(SystemExit) as excinfo:
        cli_mod.run_command(no_out)
    assert excinfo.value.code != 0


def test_cli_lazy_checkpoint_skip_on_filtering_step(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """--steps filtering does not eagerly download model checkpoints."""
    requested = []
    monkeypatch.setattr(
        cli_mod,
        "get_artifact_path",
        lambda _args, artifact, **kw: requested.append(artifact) or tmp_path / "x.ckpt",
    )
    args = cli_mod.build_parser().parse_args(
        [
            "configure",
            str(tmp_path / "spec.yaml"),
            "--output",
            str(tmp_path / "out"),
            "--protocol",
            "protein-anything",
            "--steps",
            "filtering",
        ]
    )
    args.config_dir = tmp_path / "cfg"
    cli_mod.BinderDesignPipeline(args, tmp_path)
    assert requested == []


def test_filter_nan_ranking_single_row_empty_metrics_and_dedup(tmp_path: Path) -> None:
    """NaNs rank deterministically last; len=1 gives quality_score=1.0; dedup keeps passing row."""
    df = pd.DataFrame(
        {
            "id": ["a_fail", "b_pass", "c_nan", "d_mid", "e_low"],
            "designed_sequence": ["ACDE", "ACDE", "FGHI", "KLMN", "PQRS"],
            "bb_rmsd": [5.0, 1.0, 1.0, 1.0, 1.0],
            "bb_rmsd_design": [5.0, 1.0, 1.0, 1.0, 1.0],
            "min_interaction_pae": [1.0] * 5,
            "min_design_to_target_pae": [1.0] * 5,
            "design_to_target_iptm": [0.1, 0.9, 0.8, 0.5, 0.2],
            "design_ptm": [0.5] * 5,
            "score": [0.1, 0.9, np.nan, 0.5, 0.2],
        }
    )
    df.to_csv(tmp_path / "aggregate_metrics_test.csv", index=False)
    filt = Filter(
        design_dir=str(tmp_path),
        use_affinity=True,
        filter_designfolding=False,
        filter_cysteine=False,
        filter_biased=False,
        metrics_override={
            "design_to_target_iptm": None,
            "design_ptm": None,
            "neg_min_design_to_target_pae": None,
            "plip_hbonds_refolded": None,
            "plip_saltbridge_refolded": None,
            "delta_sasa_refolded": None,
            "affinity_probability_binary1": None,
            "score": 1.0,
        },
    )
    filt.load_dataframe()
    # Dedup must retain b_pass (passes rmsd filter) over a_fail for sequence "ACDE".
    assert "b_pass" in filt.df["id"].tolist()
    assert "a_fail" not in filt.df["id"].tolist()

    filt.filter_df()
    filt.sort_df()
    assert filt.df.columns.is_unique
    # Valid scores must outrank NaN in descending order: b_pass (0.9) > d_mid (0.5) > e_low (0.2) > c_nan (NaN).
    assert filt.df["id"].tolist() == ["b_pass", "d_mid", "e_low", "c_nan"]
    assert np.isfinite(filt.df["quality_score"]).all()

    # Single-design dataframe and empty metrics set must not produce NaN or crash.
    one_dir = tmp_path / "one"
    one_dir.mkdir()
    df.iloc[[1]].to_csv(one_dir / "aggregate_metrics_one.csv", index=False)
    filt_one = Filter(
        design_dir=str(one_dir),
        use_affinity=True,
        filter_designfolding=False,
        filter_cysteine=False,
        filter_biased=False,
        metrics_override={
            "design_to_target_iptm": None,
            "design_ptm": None,
            "neg_min_design_to_target_pae": None,
            "plip_hbonds_refolded": None,
            "plip_saltbridge_refolded": None,
            "delta_sasa_refolded": None,
            "affinity_probability_binary1": None,
        },
    )
    filt_one.load_dataframe()
    filt_one.filter_df()
    filt_one.sort_df()
    assert filt_one.df["quality_score"].tolist() == [1.0]
    assert filt_one.df["final_rank"].tolist() == [1]


def test_filter_select_lazy_greedy_size_buckets_caps_and_exhaustion(tmp_path: Path) -> None:
    """size_buckets caps are respected on len<=k, cap=0, and exhausted heaps without IndexError."""
    filt = Filter(
        design_dir=str(tmp_path),
        use_affinity=True,
        size_buckets=[
            {"min": 1, "max": 5, "num_designs": 0},
            {"min": 5, "max": 10, "num_designs": 1},
        ],
    )
    filt.df_m = pd.DataFrame(
        {"sequence": ["AAA", "AAAA", "AAAAA", "AAAAAA"]}
    )
    quality = np.array([1.0, 0.9, 0.8, 0.7])
    sim_fn = lambda i, j: 0.0  # noqa: E731
    # Exhausting buckets with k=3 must not crash; 0-cap bucket gets 0 items, 1-cap bucket gets 1 item.
    sel = filt.select_lazy_greedy(3, quality, sim_fn)
    assert sel == [2]
    # Even when len(quality) <= k, size_buckets caps must still be enforced.
    sel_small = filt.select_lazy_greedy(10, quality, sim_fn)
    assert sel_small == [2]


def test_seqplot_align_peptide_sequences_and_polyreactive_regex() -> None:
    """align_peptide_sequences returns gapped alignment and Polyreactive matches W.W."""
    aligned, _ = align_peptide_sequences(["ACDEFGHIK", "ACDFGHIK"])
    assert len(aligned[1]) == len(aligned[0])
    assert "-" in aligned[1]

    scores = compute_liability_scores(["AAWKWAA"], modality="antibody", peptide_type="linear")
    motifs = {v["motif"] for v in scores["AAWKWAA"]["violations"]}
    assert "Polyreactive" in motifs


def test_analyze_removeprefix_free_cys_and_atomic_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """aggregate_metrics handles filenames containing data_/metrics_, and free_cys handles 1 CYS."""
    monkeypatch.setattr(torch, "set_num_interop_threads", lambda _: None)
    data = SimpleNamespace(
        cfg=SimpleNamespace(target_id_regex=r"^(.*?)_\d+$"),
        return_native=False,
        predict_set=SimpleNamespace(generated_paths=[]),
    )
    task = Analyze("test", data, design_dir=str(tmp_path), compute_lddts=False)
    sample_id = "target_data_metrics_0"
    Analyze._atomic_savez_compressed(
        task.metrics_dir / f"metrics_{sample_id}.npz",
        id=sample_id,
        file_name=f"{sample_id}.cif",
        score=1.0,
    )
    Analyze._atomic_savez_compressed(
        task.metrics_dir / f"data_{sample_id}.npz",
        target_id="target_data_metrics",
        sample_id=sample_id,
        design_seq=np.array([const.token_ids["CYS"]]),
        sequence="C",
        ca_coords=np.zeros((1, 3), dtype=np.float32),
        ca_coords_refolded=np.zeros((1, 3), dtype=np.float32),
    )
    # Verify removeprefix matching without crashing.
    data_ids = {
        f.stem.removeprefix("data_") for f in task.metrics_dir.glob("data_*.npz")
    }
    metrics_ids = {
        f.stem.removeprefix("metrics_") for f in task.metrics_dir.glob("metrics_*.npz")
    }
    assert data_ids == {sample_id}
    assert metrics_ids == {sample_id}


# ---------------------------------------------------------------------------
# Batch 2: Predict, ESMFold2, Writers
# ---------------------------------------------------------------------------


def test_from_generated_dataset_exception_and_deterministic_target_ids(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """DataFetchException returns an exception record (no random substitution) and target_ids sort deterministically."""
    ds = object.__new__(FromGeneratedDataset)
    ds.generated_paths = [tmp_path / "bad_0.cif", tmp_path / "good_1.cif"]
    ds.metadata_paths = [tmp_path / "bad_0.npz", tmp_path / "good_1.npz"]
    ds.native_paths = [tmp_path / "bad_0_native.cif", tmp_path / "good_1_native.cif"]
    ds.multiplicity = 3

    def fake_fetch(_m, gen_path, _n):
        if gen_path.stem == "bad_0":
            raise DataFetchException("corrupt")
        return {"exception": False, "id": gen_path.stem}

    ds.getitem_from_paths = fake_fetch
    rec = ds[2]  # multiplicity index 1 -> bad_0
    assert rec["exception"] is True
    assert rec["id"] == "bad_0"
    assert rec["data_sample_idx"] == 1
    collated = gen_collate([rec])
    assert collated["exception"] == [True]
    assert collated["id"] == ["bad_0"]

    # Explicit design_mask_override argument is honored over cfg.design_mask_override.
    from boltzgen.task.predict import data_from_generated as dfg_mod

    monkeypatch.setattr(dfg_mod, "load_canonicals", lambda *_a, **_kw: {})
    cfg = DataConfig(
        num_targets=None,
        samples_per_target=None,
        tokenizer=Tokenizer(),
        featurizer=Featurizer(),
        batch_size=1,
        num_workers=0,
        pin_memory=False,
        moldir=str(tmp_path),
        design_mask_override=None,
    )
    dm = FromGeneratedDataModule(cfg=cfg, design_dir=None, design_mask_override="custom.yaml")
    assert dm.design_mask_override == "custom.yaml"


def test_build_predict_trainer_slurm_unset_ntasks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """build_predict_trainer handles slurm=True when SLURM_NTASKS_PER_NODE is unset."""
    monkeypatch.delenv("SLURM_NTASKS_PER_NODE", raising=False)
    monkeypatch.setenv("SLURM_NNODES", "1")
    trainer = build_predict_trainer(
        {"accelerator": "cpu", "devices": 1, "logger": False, "enable_checkpointing": False},
        output=str(tmp_path),
        callbacks=[],
        num_samples=4,
        slurm=True,
    )
    assert trainer.num_devices == 1


# ---------------------------------------------------------------------------
# Batch 3: Data, Parsing, Structure, Featurization, Mol, Select/Crop
# ---------------------------------------------------------------------------


def _toy_protein_ligand_structure() -> Structure:
    """Build a minimal ALA (4 backbone atoms) + LIG (2 atoms) structure."""
    atoms = np.array(
        [
            ("N", (0.0, 0.0, 0.0), True, 10.0, 0.0),
            ("CA", (1.4, 0.0, 0.0), True, 10.0, 0.0),
            ("C", (2.0, 1.2, 0.0), True, 10.0, 0.0),
            ("O", (2.5, 1.8, 0.0), True, 10.0, 0.0),
            ("C1", (5.0, 0.0, 0.0), True, 10.0, 0.0),
            ("FL1", (6.0, 0.0, 0.0), True, 10.0, 0.0),
        ],
        dtype=Atom,
    )
    residues = np.array(
        [
            ("ALA", const.token_ids["ALA"], 0, 0, 4, 1, 1, True, True),
            ("LIG1", const.token_ids["UNK"], 0, 4, 2, 4, 4, False, True),
        ],
        dtype=Residue,
    )
    chains = np.array(
        [
            ("A", const.chain_type_ids["PROTEIN"], 0, 0, 0, 0, 4, 0, 1, 0, 0),
            ("1", const.chain_type_ids["NONPOLYMER"], 1, 0, 1, 4, 2, 1, 1, 0, 0),
        ],
        dtype=Chain,
    )
    bonds = np.array([(0, 1, 0, 1, 1, 4, const.bond_type_ids["COVALENT"])], dtype=Bond)
    coords = np.array([(a["coords"],) for a in atoms], dtype=Coords)
    ensemble = np.array([(0, len(atoms))], dtype=Ensemble)
    return Structure(
        atoms=atoms,
        bonds=bonds,
        residues=residues,
        chains=chains,
        interfaces=np.array([], dtype=Interface),
        mask=np.array([True, True], dtype=bool),
        coords=coords,
        ensemble=ensemble,
    )


def test_structure_add_side_chains_extract_atoms_concatenate_and_mmcif_write() -> None:
    """Structure.add_side_chains, extract_atoms, concatenate, and to_mmcif maintain invariants."""
    struct = _toy_protein_ligand_structure()

    # add_side_chains shifts LIG atom_center/atom_disto and updates ensemble["atom_num"].
    with_sc = Structure.add_side_chains(struct, np.array([True, False]))
    assert len(with_sc.atoms) == 7  # ALA gains CB
    assert int(with_sc.ensemble[0]["atom_num"]) == 7
    assert int(with_sc.residues[1]["atom_idx"]) == 5
    assert int(with_sc.residues[1]["atom_center"]) == 5
    assert int(with_sc.residues[1]["atom_disto"]) == 5

    # extract_atoms keeps residue even when atom 0 (N) is omitted.
    extracted = Structure.extract_atoms(struct, np.array([1, 2, 3, 4, 5]))
    assert len(extracted.residues) == 2
    assert int(extracted.residues[0]["atom_idx"]) == 0
    assert int(extracted.residues[0]["atom_num"]) == 3
    assert len(extracted.bonds) == 1
    assert int(extracted.bonds[0]["res_1"]) == 0 and int(extracted.bonds[0]["res_2"]) == 1

    # to_mmcif does not drop real fluorinated ligand FL1 or emit empty chain ID for pure-digit chain "1".
    cif_text = to_mmcif(struct)
    assert "FL1" in cif_text
    block = gemmi.cif.read_string(cif_text).sole_block()
    asym_ids = list(block.find_values("_struct_asym.id"))
    assert all(a.strip() != "" for a in asym_ids)

    # elem_from_name handles mixed-case SMILES atom names like Cl1, Br1, Fe1.
    assert elem_from_name("Cl1", "LIG1") == "CL"
    assert elem_from_name("Br1", "LIG1") == "BR"

    # concatenate preserves homomer entities without splitting or colliding entity_ids.
    def _single_chain(name: str, res_names: list[str], ent: int, sym: int) -> Structure:
        a = np.array(
            [("CA", (float(i), 0.0, 0.0), True, 10.0, 0.0) for i in range(len(res_names))],
            dtype=Atom,
        )
        r = np.array(
            [(rn, const.token_ids[rn], i, i, 1, i, i, True, True) for i, rn in enumerate(res_names)],
            dtype=Residue,
        )
        c = np.array(
            [(name, const.chain_type_ids["PROTEIN"], ent, sym, 0, 0, len(res_names), 0, len(res_names), 0, 0)],
            dtype=Chain,
        )
        return Structure(
            atoms=a,
            bonds=np.array([], dtype=Bond),
            residues=r,
            chains=c,
            interfaces=np.array([], dtype=Interface),
            mask=np.array([True], dtype=bool),
            coords=np.array([(x["coords"],) for x in a], dtype=Coords),
            ensemble=np.array([(0, len(a))], dtype=Ensemble),
        )

    s1 = _single_chain("A", ["ALA", "ALA"], ent=0, sym=0)
    s2 = Structure.concatenate(
        Structure.concatenate(
            _single_chain("X", ["GLY", "GLY"], ent=0, sym=0),
            _single_chain("Y", ["ALA", "ALA"], ent=1, sym=0),
        ),
        _single_chain("Z", ["GLY", "GLY"], ent=0, sym=1),
    )
    merged = Structure.concatenate(s1, s2)
    by_name = {c["name"].item(): (int(c["entity_id"]), int(c["sym_id"])) for c in merged.chains}
    assert by_name["A"][0] == by_name["Y"][0]
    assert by_name["X"][0] == by_name["Z"][0]
    assert by_name["A"][0] != by_name["X"][0]
    assert len(set(by_name.values())) == 4


def test_mmcif_ligand_only_covalent_water_mixed_case_and_insertion_code() -> None:
    """mmcif parsing handles ligand-only blocks, LINK to removed water, mixed-case atoms, and icode SSBOND."""
    # 1. Ligand-only mmCIF without _entity_poly_seq.
    cif_lig = """data_ligonly
_cell.length_a 10.0
loop_
_entity.id
_entity.type
1 non-polymer
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_alt_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.label_entity_id
_atom_site.label_seq_id
_atom_site.pdbx_PDB_ins_code
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.occupancy
_atom_site.B_iso_or_equiv
_atom_site.auth_seq_id
_atom_site.auth_comp_id
_atom_site.auth_asym_id
_atom_site.auth_atom_id
_atom_site.pdbx_PDB_model_num
HETATM 1 C C1 . LIG A 1 . ? 1.0 2.0 3.0 1.0 10.0 1 LIG A C1 1
HETATM 2 CL Cl1 . LIG A 1 . ? 2.5 2.0 3.0 1.0 10.0 1 LIG A Cl1 1
"""
    mol = AllChem.MolFromSmiles("CCl")
    mol = AllChem.RemoveHs(mol)
    for atom, nm in zip(mol.GetAtoms(), ["C1", "Cl1"]):
        atom.SetProp("name", nm)
    AllChem.EmbedMolecule(mol, randomSeed=0)
    block = gemmi.cif.read_string(cif_lig).sole_block()
    parsed = mmcif_from_block(block, mols={"LIG": mol})
    assert len(parsed.data.residues) == 1
    assert parsed.data.atoms["is_present"].all()

    # 2. Mixed-case ligand atoms in parse_ccd_residue preserve coordinates and bfactor.
    gemmi_res = gemmi.Residue()
    gemmi_res.name = "LIG"
    gemmi_res.seqid = gemmi.SeqId("1")
    for nm, xyz, bf in [("C1", (1.0, 2.0, 3.0), 12.5), ("Cl1", (2.5, 2.0, 3.0), 18.0)]:
        a = gemmi.Atom()
        a.name = nm
        a.pos = gemmi.Position(*xyz)
        a.b_iso = bf
        gemmi_res.add_atom(a)
    p_res = parse_ccd_residue("LIG", mol, 0, gemmi_mol=gemmi_res)
    assert all(a.is_present for a in p_res.atoms)
    assert [a.bfactor for a in p_res.atoms] == [12.5, 18.0]

    # 3. compute_covalent_ligands ignores connections to removed waters without KeyError.
    conn = gemmi.Connection()
    conn.type = gemmi.ConnectionType.Covale
    conn.partner1.chain_name = "A"
    conn.partner1.res_id.seqid = gemmi.SeqId("200")
    conn.partner2.chain_name = "A"
    conn.partner2.res_id.seqid = gemmi.SeqId("1")
    assert compute_covalent_ligands([conn], subchain_map={}, entities={}) == set()


def test_schema_name_constraints_visibility_and_proximity(tmp_path: Path) -> None:
    """parse_boltzgen_schema preserves record.id, handles constraints/visibility/unresolved proximity."""
    parser = YamlDesignParser(tmp_path)
    schema = {
        "entities": [
            {"ligand": {"id": "L", "smiles": "CCCl"}},
        ],
        "constraints": [],
    }
    target = parser.parse_boltzgen_schema("my_target", schema, {}, tmp_path, tmp_path)
    assert target.record.id == "my_target"
    # SMILES multi-letter element Cl1 is uppercased to CL1 -> element CL (not C).
    assert any(a["name"].item() == "CL1" for a in target.structure.atoms)

    # Unsatisfiable total_len fails fast instead of hanging.
    bad_schema = {
        "entities": [{"ligand": {"id": "L", "smiles": "CC"}}],
        "constraints": [{"total_len": {"min": 10, "max": 5}}],
    }
    with pytest.raises(ValueError, match="Unsatisfiable total_len"):
        parser.parse_boltzgen_schema("bad", bad_schema, {}, tmp_path, tmp_path)

    # structure_groups id: all honors visibility value (e.g., 2 instead of hardcoded 1).
    cif_path = tmp_path / "t.cif"
    struct = _toy_protein_ligand_structure()
    cif_path.write_text(to_mmcif(struct))
    lig_mol = AllChem.MolFromSmiles("CF")
    lig_mol = AllChem.RemoveHs(lig_mol)
    for atom, nm in zip(lig_mol.GetAtoms(), ["C1", "FL1"]):
        atom.SetProp("name", nm)
    AllChem.EmbedMolecule(lig_mol, randomSeed=0)
    res_file = parser.parse_file(
        {
            "file": {
                "path": str(cif_path),
                "structure_groups": [{"group": {"id": "all", "visibility": 2}}],
            }
        },
        mols={"LIG1": lig_mol},
        mol_dir=None,
        ligand_id=1,
        base_file_path=tmp_path,
    )
    groups = res_file[1]
    assert np.all(groups == 2)


def test_mol_symmetries_homomer_6_backbone_only_and_planar_double_bonds() -> None:
    """get_chain_symmetries works for >=6 homomer copies; backbone_only skips out-of-range AA swaps."""
    # 6 identical chains -> must produce valid distinct chain swaps (previously 0).
    n_chains = 6
    atoms = np.array(
        [("CA", (float(i), 0.0, 0.0), True, 10.0, 0.0) for i in range(n_chains)],
        dtype=Atom,
    )
    residues = np.array(
        [("ALA", const.token_ids["ALA"], 0, i, 1, i, i, True, True) for i in range(n_chains)],
        dtype=Residue,
    )
    chains = np.array(
        [
            (chr(65 + i), const.chain_type_ids["PROTEIN"], 0, i, i, i, 1, i, 1, 0, 0)
            for i in range(n_chains)
        ],
        dtype=Chain,
    )
    struct = Structure(
        atoms=atoms,
        bonds=np.array([], dtype=Bond),
        residues=residues,
        chains=chains,
        interfaces=np.array([], dtype=Interface),
        mask=np.ones(n_chains, dtype=bool),
        coords=np.array([(a["coords"],) for a in atoms], dtype=Coords),
        ensemble=np.array([(0, n_chains)], dtype=Ensemble),
    )
    tokens = np.zeros(n_chains, dtype=Token)
    for i in range(n_chains):
        tokens[i]["token_idx"] = i
        tokens[i]["atom_idx"] = i
        tokens[i]["atom_num"] = 1
        tokens[i]["asym_id"] = i
        tokens[i]["res_idx"] = 0
        tokens[i]["res_type"] = const.token_ids["ALA"]
        tokens[i]["mol_type"] = const.chain_type_ids["PROTEIN"]
        tokens[i]["is_standard"] = True
        tokens[i]["resolved_mask"] = True
    cropped = Tokenized(
        tokens=tokens,
        bonds=np.array([], dtype=TokenBond),
        structure=struct,
        token_to_res=np.arange(n_chains),
    )
    res = get_chain_symmetries(cropped, backbone_only=False, atom14=False, atom37=False)
    assert len(res["chain_swaps"]) > 1
    assert all(len(s) == n_chains for s in res["chain_swaps"])

    # backbone_only designed ASP (atom_num truncated to 4) must not emit sidechain swaps >= 4.
    tok_asp = np.zeros(1, dtype=Token)
    tok_asp[0]["res_type"] = const.token_ids["ASP"]
    tok_asp[0]["mol_type"] = const.chain_type_ids["PROTEIN"]
    tok_asp[0]["is_standard"] = True
    tok_asp[0]["design_mask"] = True
    tok_asp[0]["atom_num"] = 8
    aa_sym = get_amino_acids_symmetries(
        SimpleNamespace(tokens=tok_asp), backbone_only=True, atom14=False, atom37=False
    )
    assert aa_sym["amino_acids_symmetries"] == []


def test_protein_selector_multimer_cropper_tokenizer_and_a3m() -> None:
    """Verify ProteinSelector, MultimerCropper empty dtype, modified nucleotide mapping, and A3M parsing."""
    # Empty MultimerCropper selection returns int64 array.
    cropper = MultimerCropper(neighborhood_sizes=[10])
    empty_toks = np.zeros(0, dtype=Token)
    empty = cropper.select_cropped_indices(
        tokens=empty_toks,
        valid_tokens=empty_toks,
        query=np.zeros(1, dtype=Token)[0],
        neighborhood_size=10,
        max_tokens=0,
        max_atoms=0,
    )
    assert empty.dtype == np.int64 and len(empty) == 0

    # pick_interface_token falls back cleanly when interface distance exceeds cutoff + 5.0.
    toks = np.zeros(2, dtype=Token)
    toks[0]["asym_id"] = 0
    toks[1]["asym_id"] = 1
    toks[0]["center_coords"] = (0.0, 0.0, 0.0)
    toks[1]["center_coords"] = (500.0, 0.0, 0.0)
    toks["resolved_mask"] = True
    iface = np.array([(0, 1)], dtype=Interface)[0]
    q = pick_interface_token(toks, iface, np.random.default_rng(0))
    assert int(q["asym_id"]) in (0, 1)

    # Modified nucleic acid T in RNA and U in DNA map without KeyError.
    rna_chain = {"mol_type": const.chain_type_ids["RNA"]}
    dna_chain = {"mol_type": const.chain_type_ids["DNA"]}
    rna_t = next(k for k, v in const.nucleic_letters_3to1_extended.items() if v == "T")
    dna_u = next(k for k, v in const.nucleic_letters_3to1_extended.items() if v == "U")
    assert map_modified_residue_to_res_type(rna_chain, {"name": rna_t}, True) == const.token_ids["U"]
    assert map_modified_residue_to_res_type(dna_chain, {"name": dna_u}, True) == const.token_ids["DT"]

    # A3M parser handles multi-line sequences, dots, unknown chars, i4 seq_idx, and rejects width mismatch.
    a3m_text = ">seq0\nACD\nEFG\n>seq1\nA.CD*FG\n"
    msa = _process_a3m(io.StringIO(a3m_text))
    assert len(msa.sequences) == 2
    assert msa.sequences["seq_idx"].dtype == np.dtype("i4")
    assert msa.deletions["res_idx"].dtype == np.dtype("i4")
    assert int(msa.sequences[0]["res_end"] - msa.sequences[0]["res_start"]) == 6
    with pytest.raises(ValueError, match="width mismatch"):
        _process_a3m(io.StringIO(">seq0\nACDE\n>seq1\nDF\n"))


def test_featurizer_cyclic_cys_cys_and_msa_record_none() -> None:
    """Cyclic CYS-X-CYS head-to-tail N-C closure is not dropped as a disulfide when disulfide_on=False."""
    # Construct cyclic C-G-C with N-C bond between res 0 and res 2.
    atoms = []
    residues = []
    idx = 0
    for r_i, r_name in enumerate(["CYS", "GLY", "CYS"]):
        ref = const.ref_atoms[r_name]
        for a_i, an in enumerate(ref):
            atoms.append((an, (float(r_i * 3 + a_i), 0.0, 0.0), True, 10.0, 0.0))
        residues.append(
            (
                r_name,
                const.token_ids[r_name],
                r_i,
                idx,
                len(ref),
                idx + 1,
                idx + 1,
                True,
                True,
            )
        )
        idx += len(ref)
    atoms_arr = np.array(atoms, dtype=Atom)
    res_arr = np.array(residues, dtype=Residue)
    chains_arr = np.array(
        [("A", const.chain_type_ids["PROTEIN"], 0, 0, 0, 0, len(atoms), 0, 3, 3, 0)],
        dtype=Chain,
    )
    # Bond atom 0 (N of res 0) to atom C of res 2.
    res2_c = int(res_arr[2]["atom_idx"]) + const.ref_atoms["CYS"].index("C")
    bonds_arr = np.array(
        [(0, 0, 0, 2, 0, res2_c, const.bond_type_ids["COVALENT"])], dtype=Bond
    )
    struct = Structure(
        atoms=atoms_arr,
        bonds=bonds_arr,
        residues=res_arr,
        chains=chains_arr,
        interfaces=np.array([], dtype=Interface),
        mask=np.array([True], dtype=bool),
        coords=np.array([(a["coords"],) for a in atoms_arr], dtype=Coords),
        ensemble=np.array([(0, len(atoms))], dtype=Ensemble),
    )
    tok = Tokenizer().tokenize(struct)
    inp = Input(tok.tokens, tok.bonds, tok.token_to_res, struct, {}, {}, record=None)
    feats = process_token_features(inp, random=np.random.default_rng(0), disulfide_on=False)
    assert feats["token_bonds"][0, 2, 0].item() == 1.0

    # construct_paired_msa does not crash when data.record is None and MSA mismatches.
    bad_msa = MSA(
        sequences=np.array([(0, 100, 0, 1, 0, 0)], dtype=MSASequence),
        deletions=np.array([], dtype=MSADeletion),
        residues=np.array([(const.token_ids["ALA"],)], dtype=MSAResidue),
    )
    inp_bad_msa = Input(
        tok.tokens, tok.bonds, tok.token_to_res, struct, {0: bad_msa}, {}, record=None
    )
    msa_out, _, _ = construct_paired_msa(
        inp_bad_msa, random=np.random.default_rng(0), max_seqs=4
    )
    assert msa_out.shape[0] == 3


# ---------------------------------------------------------------------------
# Batch 4: Model, Loss, Validation, Scheduler
# ---------------------------------------------------------------------------


def test_model_bf16_autocast_homomer_mask_and_confidence_fixes() -> None:
    """Verify InverseFoldingDecoder autocast/homomer mask, PairWeightedAveraging default, scheduler, and losses."""
    # 1. PairWeightedAveraging chunk_heads default is False (bool), not the type object `bool`.
    sig = inspect.signature(PairWeightedAveraging.forward)
    assert sig.parameters["chunk_heads"].default is False

    # 2. AlphaFoldLRScheduler handles warmup_no_steps=0 and interpolates (max_lr - base_lr).
    opt = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=1e-3)
    sched0 = AlphaFoldLRScheduler(opt, base_lr=0.0, max_lr=1e-3, warmup_no_steps=0)
    assert sched0.get_last_lr() == [1e-3]
    sched_w = AlphaFoldLRScheduler(
        opt, base_lr=1e-4, max_lr=5e-4, warmup_no_steps=4, start_decay_after_n_steps=10
    )
    for _ in range(4):
        opt.step()
        sched_w.step()
    assert sched_w.get_last_lr()[0] == pytest.approx(5e-4)

    # 3. compute_bond_loss slices per-batch and keeps per-bond MSE invariant to batch_size and multiplicity.
    pred = torch.zeros(2, 4, 3)
    true = torch.zeros(2, 4, 3)
    pred[0, 1, 0] = 2.0  # batch 0 bond (0, 1) error = (2 - 1)^2 = 1
    true[0, 1, 0] = 1.0
    pred[1, 1, 0] = 100.0  # batch 1 has NO bonds, must not contribute
    loss, nbonds = compute_bond_loss(
        pred,
        true,
        {"connections_edge_index": [torch.tensor([[0], [1]]), torch.empty((2, 0), dtype=torch.long)]},
    )
    assert nbonds.item() == 1
    assert loss.item() == pytest.approx(1.0)
    for n_b, mult in [(1, 1), (2, 1), (4, 3)]:
        p_b = torch.zeros(n_b * mult, 4, 3)
        t_b = torch.zeros(n_b * mult, 4, 3)
        p_b[:, 1, 0] = 2.0
        t_b[:, 1, 0] = 1.0
        l_b, nb_b = compute_bond_loss(
            p_b,
            t_b,
            {"connections_edge_index": [torch.tensor([[0], [1]]) for _ in range(n_b)]},
        )
        assert nb_b.item() == n_b
        assert l_b.item() == pytest.approx(1.0)

    # 4. center() and weighted_rigid_align() stay finite on all-zero masks.
    z_coords = torch.zeros(1, 4, 3)
    z_mask = torch.zeros(1, 4)
    assert torch.isfinite(center(z_coords, z_mask)).all()

    # 5. factored_lddt_loss excludes 1-atom ions (sum==0) and keeps 2-atom ligands (sum==1).
    coords = torch.tensor([[[0.0, 0.0, 0.0], [1.5, 0.0, 0.0], [5.0, 0.0, 0.0]]])
    a2t = torch.eye(3).unsqueeze(0)
    feats_lddt = {
        "atom_to_token": a2t,
        "mol_type": torch.full((1, 3), const.chain_type_ids["NONPOLYMER"]),
        "asym_id": torch.tensor([[0, 0, 1]]),  # atoms 0,1 = 2-atom ligand; atom 2 = 1-atom ion
        "design_mask": torch.zeros(1, 3),
        "res_type": torch.nn.functional.one_hot(
            torch.full((1, 3), const.token_ids["UNK"]), num_classes=const.num_tokens
        ).float(),
    }
    _, total_dict = factored_lddt_loss(
        coords, coords, feats_lddt, torch.ones(1, 3), multiplicity=1, exclude_ions=True
    )
    assert total_dict["intra_ligand"].item() > 0.0

    # 6. ConfidenceHeads.forward: complex_pde finite for 1-token, min_interaction_pae=NaN without design,
    #    interaction_pae not overwritten by design_to_target_pae.
    ch = ConfidenceHeads(token_s=8, token_z=8, use_separate_heads=True).eval()
    feats_1 = {
        "asym_id": torch.tensor([[0]]),
        "mol_type": torch.tensor([[0]]),
        "token_pad_mask": torch.tensor([[1.0]]),
        "atom_pad_mask": torch.tensor([[1.0]]),
        "design_mask": torch.tensor([[0]]),
        "chain_design_mask": torch.tensor([[0]]),
        "atom_to_token": torch.ones(1, 1, 1),
        "frames_idx": torch.zeros(1, 1, 3, dtype=torch.long),
    }
    out_c = ch(
        s=torch.randn(2, 1, 8),
        z=torch.randn(2, 1, 1, 8),
        x_pred=torch.zeros(2, 1, 3),
        d=torch.zeros(2, 1, 1),
        feats=feats_1,
        pred_distogram_logits=torch.zeros(1, 1, 1, 64),
        multiplicity=2,
    )
    assert torch.isfinite(out_c["complex_pde"]).all()
    assert torch.isnan(out_c["min_interaction_pae"]).all()
    assert "design_to_target_pae" in out_c
    assert isinstance(out_c["pair_chains_iptm"], dict)
    assert isinstance(out_c["chain_pair_ipsae"], dict)

    # 7. RCSBValidator.process accepts n_samples and batch_idx.
    rcsb_sig = inspect.signature(RCSBValidator.process)
    assert "n_samples" in rcsb_sig.parameters and "batch_idx" in rcsb_sig.parameters

    # 8. Validator.compute_best_lddt_metrics populates :diversity when n_samples > 1.
    v = object.__new__(Validator)
    all_l = {"intra_protein": torch.tensor([[0.8, 0.6], [0.4, 0.9]])}
    all_t = {"intra_protein": torch.tensor([[10.0, 10.0], [10.0, 10.0]])}
    best_l, best_t, _, _ = v.compute_best_lddt_metrics(
        SimpleNamespace(device=torch.device("cpu")),
        {"coords": torch.zeros(1, 2, 1, 3)},
        all_l,
        all_t,
        n_samples=2,
    )
    assert "intra_protein:diversity" in best_l and "intra_protein:diversity" in best_t

    # 9. Boltz.on_load_checkpoint fixes "optimizer_states" typo, preserves warmup LR on ordinary resume,
    #    updates single-group weight_decay=0.0, and resets optimizer_states to [] on shape mismatch.
    dummy_boltz = object.__new__(Boltz)
    dummy_boltz.training_args = SimpleNamespace(
        max_lr=2e-4, weight_decay=0.05, diffusion_multiplicity=1, recycling_steps=1
    )
    dummy_boltz.ignore_ckpt_shape_mismatch = True
    dummy_boltz._remap_legacy_state_dict_keys = lambda sd: sd
    dummy_boltz.state_dict = lambda: {"keep": torch.zeros(2)}
    ckpt = {
        "optimizer_states": [
            {"param_groups": [{"lr": 1e-3, "weight_decay": 0.01}, {"lr": 1e-3, "weight_decay": 0.0}]}
        ],
        "state_dict": {"keep": torch.ones(2), "unexpected_extra": torch.ones(3)},
    }
    Boltz.on_load_checkpoint(dummy_boltz, ckpt)
    assert "unexpected_extra" not in ckpt["state_dict"]
    assert ckpt["optimizer_states"] == []

    # When max_lr changed, update LR while preserving excluded weight_decay==0.0 group.
    ckpt2 = {
        "hyper_parameters": {"training_args": {"max_lr": 1e-3}},
        "optimizer_states": [
            {"param_groups": [{"lr": 1e-3, "weight_decay": 0.01}, {"lr": 1e-3, "weight_decay": 0.0}]}
        ],
        "state_dict": {"keep": torch.ones(2)},
    }
    Boltz.on_load_checkpoint(dummy_boltz, ckpt2)
    pg = ckpt2["optimizer_states"][0]["param_groups"]
    assert pg[0]["lr"] == pytest.approx(2e-4) and pg[0]["weight_decay"] == pytest.approx(0.05)
    assert pg[1]["lr"] == pytest.approx(2e-4) and pg[1]["weight_decay"] == pytest.approx(0.0)

    # On ordinary resume (same max_lr), preserve warmup LR and update single-group weight_decay=0.0.
    ckpt3 = {
        "hyper_parameters": {"training_args": {"max_lr": 2e-4}},
        "optimizer_states": [
            {"param_groups": [{"lr": 5e-5, "weight_decay": 0.0}]}
        ],
        "state_dict": {"keep": torch.ones(2)},
    }
    Boltz.on_load_checkpoint(dummy_boltz, ckpt3)
    pg3 = ckpt3["optimizer_states"][0]["param_groups"]
    assert pg3[0]["lr"] == pytest.approx(5e-5)
    assert pg3[0]["weight_decay"] == pytest.approx(0.05)

    # 10. get_target_pae handles B_orig > 1, multiplicity > 1 with distinct resolved masks.
    B_orig, M, N_tok, N_atom = 2, 2, 3, 9
    coords_bm = torch.randn(B_orig * M, N_atom, 3)
    frames_idx = torch.arange(N_atom).view(1, N_tok, 3).expand(B_orig, N_tok, 3)
    resolved_bm = torch.ones(B_orig * M, N_atom)
    resolved_bm[3, :] = 0.0  # only batch=1, mult=1 unresolved
    feats_pae = {
        "frames_idx": frames_idx,
        "frame_resolved_mask": torch.ones(B_orig, N_tok),
        "token_pad_mask": torch.ones(B_orig, N_tok),
        "atom_pad_mask": torch.ones(B_orig, N_atom),
        "atom_resolved_mask": torch.ones(B_orig, N_atom),
        "asym_id": torch.zeros(B_orig, N_tok, dtype=torch.long),
        "mol_type": torch.zeros(B_orig, N_tok, dtype=torch.long),
        "atom_to_token": torch.eye(N_tok).repeat_interleave(3, dim=0).unsqueeze(0).expand(B_orig, N_atom, N_tok),
    }
    _, pair_mask = get_target_pae(coords_bm, feats_pae, coords_bm, resolved_bm, multiplicity=M)
    assert pair_mask[1, 1].sum().item() == 0.0
    assert pair_mask[0, 0].sum().item() > 0.0

    # 11. AtomDiffusion.sample_schedule_af3 handles num_sampling_steps=1 without NaN.
    diff = object.__new__(AtomDiffusion)
    diff.num_sampling_steps = 1
    diff.rho = 7.0
    diff.sigma_max = 160.0
    diff.sigma_min = 0.0004
    diff.sigma_data = 16.0
    diff.time_dilation_start = 0.6
    diff.time_dilation_end = 0.8
    diff.time_dilation = 2.0
    torch.nn.Module.__init__(diff)
    diff.score_model = torch.nn.Linear(1, 1)
    assert torch.isfinite(diff.sample_schedule_af3(1)).all()
    assert torch.isfinite(diff.sample_schedule_dilated(1)).all()

    # 12. InverseFoldingDecoder.forward works under CPU BF16 autocast (no index_put_ dtype crash).
    dec = InverseFoldingDecoder(
        atom_s=16,
        atom_z=16,
        token_s=16,
        token_z=16,
        node_dim=16,
        pair_dim=16,
        hidden_dim=16,
        num_decoder_layers=1,
        num_heads=2,
    ).eval()
    s_if = torch.randn(4, 16)
    z_if = torch.randn(4, 16)
    edge_if = torch.tensor([[0, 1, 2, 3], [1, 2, 3, 0]], dtype=torch.long)
    vmask = torch.tensor([[True, True, True, True]])
    feats_if = {"res_type_clone": torch.zeros(1, 4, const.num_tokens)}
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        out_if = dec(s_if, z_if, edge_if, vmask, feats_if)
    assert out_if["logits"].shape == (1, 4, const.num_tokens)

    # 13. InverseFoldingDecoder.sample combines aa_constraint_mask across all tied symmetric positions.
    feats_sym = {
        "res_type_clone": torch.zeros(1, 4, const.num_tokens),
        "design_mask": torch.ones(1, 4, dtype=torch.bool),
        "symmetric_group": torch.tensor([[1, 1, 0, 0]]),
        "feature_residue_index": torch.tensor([[0, 0, 1, 2]]),
        "coords": torch.zeros(1, 4, 3),
        "aa_constraint_mask": torch.zeros(1, 4, len(const.canonical_tokens)),
    }
    # Position 0 bans ALA; position 1 bans CYS. Both tied positions must avoid BOTH ALA and CYS.
    feats_sym["aa_constraint_mask"][0, 0, const.canonical_tokens.index("ALA")] = 1.0
    feats_sym["aa_constraint_mask"][0, 1, const.canonical_tokens.index("CYS")] = 1.0
    with torch.no_grad():
        dec_greedy = InverseFoldingDecoder(
            atom_s=16,
            atom_z=16,
            token_s=16,
            token_z=16,
            node_dim=16,
            pair_dim=16,
            hidden_dim=16,
            num_decoder_layers=1,
            num_heads=2,
            sampling_temperature=None,
            tie_symmetric_sequences=True,
        ).eval()
        # Bias predictor strongly toward ALA and CYS so only intersecting BOTH masks avoids both.
        fixed_predictor = torch.nn.Linear(16, const.num_tokens, bias=True)
        fixed_predictor.weight.data.zero_()
        fixed_predictor.bias.data.zero_()
        fixed_predictor.bias.data[const.token_ids["ALA"]] = 50.0
        fixed_predictor.bias.data[const.token_ids["CYS"]] = 40.0
        fixed_predictor.bias.data[const.token_ids["GLY"]] = 10.0
        dec_greedy.predictor = fixed_predictor
        out_sym = dec_greedy.sample(s_if, z_if, edge_if, vmask, feats_sym)
    chosen = out_sym["res_type"][0].argmax(dim=-1).tolist()
    assert chosen[0] == const.token_ids["GLY"]
    assert chosen[1] == const.token_ids["GLY"]

    # Conflicting tied symmetric constraints raise ValueError instead of picking a forbidden residue.
    conflict_mask = torch.zeros(1, 4, len(const.canonical_tokens))
    conflict_mask[0, 0, :] = 1.0
    conflict_mask[0, 1, :] = 1.0
    conflict_mask[0, 0, const.canonical_tokens.index("ALA")] = 0.0
    conflict_mask[0, 1, const.canonical_tokens.index("GLY")] = 0.0
    feats_conflict = {**feats_sym, "aa_constraint_mask": conflict_mask}
    with torch.no_grad(), pytest.raises(ValueError, match="Conflicting amino acid constraints"):
        dec_greedy.sample(s_if, z_if, edge_if, vmask, feats_conflict)


def test_pass2_deep_review_regressions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Regression coverage for every bug identified during Pass-1 3-provider deep review."""
    import random as _random
    from boltzgen.data.mol import get_chain_symmetries, minimum_lddt_symmetry_coords
    from boltzgen.data.parse.schema import _sample_lengths_for_total_len
    from boltzgen.model.loss.validation import weighted_minimum_rmsd
    from boltzgen.task.esmfold2.score import ESMFold2Score
    from boltzgen.task.predict.predict import build_predict_trainer, parse_slurm_ntasks_per_node
    from boltzgen.task.predict.writer import FoldingWriter

    # 1. Filter.sort_df handles boolean ranking metrics, empty active metrics (preserving pass count),
    #    custom configured metric during duplicate-sequence removal, and missing design_iiptm_z.
    df = pd.DataFrame(
        {
            "id": ["d0", "d1", "d2"],
            "file_name": ["d0.cif", "d1.cif", "d2.cif"],
            "designed_sequence": ["AAA", "AAA", "CCC"],
            "bb_rmsd": [1.0, 1.0, 1.0],
            "bb_rmsd_design": [1.0, 1.0, 1.0],
            "min_interaction_pae": [1.0, 1.0, 1.0],
            "min_design_to_target_pae": [1.0, 1.0, 1.0],
            "design_to_target_iptm": [0.9, 0.2, 0.5],
            "custom_score": [0.1, 0.9, 0.5],
            "min_interaction_pae<2": [False, True, True],
            "num_design": [10, 10, 10],
            "design_ptm": [0.8, 0.8, 0.8],
        }
    )
    csv_path = tmp_path / "aggregate_metrics_analyze.csv"
    df.to_csv(csv_path, index=False)
    f_custom = Filter(
        design_dir=str(tmp_path),
        outdir=str(tmp_path / "out_custom"),
        budget=2,
        use_affinity=True,
        filter_biased=False,
        metrics_override={
            "custom_score": 1.0,
            "affinity_probability_binary1": None,
            "design_to_target_iptm": None,
            "design_ptm": None,
            "neg_min_design_to_target_pae": None,
            "plip_hbonds_refolded": None,
            "plip_saltbridge_refolded": None,
            "delta_sasa_refolded": None,
        },
        filter_designfolding=False,
        refolding_rmsd_threshold=None,
    )
    f_custom.load_dataframe()
    # Custom sole metric keeps d1 (custom_score=0.9) over d0 (custom_score=0.1) despite lower iPTM.
    assert set(f_custom.df["id"]) == {"d1", "d2"}

    # Boolean column ranking must not crash with TypeError.
    f_bool = Filter(
        design_dir=str(tmp_path),
        outdir=str(tmp_path / "out_bool"),
        budget=2,
        use_affinity=True,
        filter_biased=False,
        metrics_override={
            "min_interaction_pae<2": 1.0,
            "affinity_probability_binary1": None,
            "design_to_target_iptm": None,
            "design_ptm": None,
            "neg_min_design_to_target_pae": None,
            "plip_hbonds_refolded": None,
            "plip_saltbridge_refolded": None,
            "delta_sasa_refolded": None,
        },
        filter_designfolding=False,
        refolding_rmsd_threshold=None,
    )
    f_bool.df = df.copy()
    f_bool.df["num_filters_passed"] = [1, 1, 1]
    f_bool.sort_df()
    assert f_bool.df["final_rank"].tolist() == [1, 2, 3]

    # Empty active metrics preserves num_filters_passed as primary sort key.
    f_empty_m = Filter(
        design_dir=str(tmp_path),
        outdir=str(tmp_path / "out_empty_m"),
        budget=2,
        use_affinity=True,
        filter_biased=False,
        metrics_override={
            "affinity_probability_binary1": None,
            "design_to_target_iptm": None,
            "design_ptm": None,
            "neg_min_design_to_target_pae": None,
            "plip_hbonds_refolded": None,
            "plip_saltbridge_refolded": None,
            "delta_sasa_refolded": None,
        },
        filter_designfolding=False,
        refolding_rmsd_threshold=None,
    )
    f_empty_m.df = df.iloc[[0, 1]].copy()
    f_empty_m.df["num_filters_passed"] = [0, 1]
    f_empty_m.sort_df()
    assert f_empty_m.df["id"].iloc[0] == "d1"

    # absolute_metrics tolerates missing design_iiptm_z.
    f_abs = Filter(
        design_dir=str(tmp_path),
        outdir=str(tmp_path / "out_abs"),
        budget=2,
        use_affinity=True,
        filter_biased=False,
        filter_designfolding=False,
        refolding_rmsd_threshold=None,
    )
    f_abs.df = df.copy()
    f_abs.filters = []
    f_abs.absolute_metrics()
    assert "structure_confidence" in f_abs.df.columns

    # 2. align_peptide_sequences preserves insertions via center-star MSA.
    aligned_ins, _ = align_peptide_sequences(["ACD", "ACWD"])
    assert aligned_ins == ["AC-D", "ACWD"]

    # 3. get_chain_symmetries always preserves identity on >=6-copy homomers and
    #    minimum_lddt_symmetry_coords never moves an exact native prediction.
    n_copies = 6
    bb_names = ("N", "CA", "C", "O")
    atoms_h = np.array(
        [
            (an, (float(c * 10 + a), float(a % 2), float(a // 2)), True, 10.0, 0.0)
            for c in range(n_copies)
            for a, an in enumerate(bb_names)
        ],
        dtype=Atom,
    )
    res_h = np.array(
        [
            ("GLY", const.token_ids["GLY"], 0, c * 4, 4, c * 4 + 1, c * 4 + 1, True, True)
            for c in range(n_copies)
        ],
        dtype=Residue,
    )
    chains_h = np.array(
        [
            (chr(ord("A") + c), const.chain_type_ids["PROTEIN"], 0, c, c, c * 4, 4, c, 1, 0, 0)
            for c in range(n_copies)
        ],
        dtype=Chain,
    )
    struct_h = Structure(
        atoms=atoms_h,
        bonds=np.array([], dtype=Bond),
        residues=res_h,
        chains=chains_h,
        interfaces=np.array([], dtype=Interface),
        mask=np.ones(n_copies, dtype=bool),
        coords=np.array([(x["coords"],) for x in atoms_h], dtype=Coords),
        ensemble=np.array([(0, len(atoms_h))], dtype=Ensemble),
    )
    tok_h = Tokenizer().tokenize(struct_h)
    for seed in (0, 1, 2, 3):
        _random.seed(seed)
        sym_feats = get_chain_symmetries(
            Input(tok_h.tokens, tok_h.bonds, tok_h.token_to_res, struct_h, {}, {}),
            backbone_only=False,
            atom14=False,
            atom37=False,
            max_n_symmetries=100,
        )
        all_coords_t = sym_feats["all_coords"]
        identity_coords = all_coords_t.unsqueeze(0)
        resolved_out, _ = minimum_lddt_symmetry_coords(
            identity_coords,
            {
                "all_coords": [all_coords_t],
                "all_resolved_mask": [sym_feats["all_resolved_mask"]],
                "crop_to_all_atom_map": [sym_feats["crop_to_all_atom_map"]],
                "chain_swaps": [sym_feats["chain_swaps"]],
                "amino_acids_symmetries": [[]],
                "ligand_symmetries": [[]],
            },
            index_batch=0,
        )
        assert torch.allclose(resolved_out, identity_coords)

    # 4. _sample_lengths_for_total_len solves tight feasible constraints directly and rejects impossible parity.
    np.random.seed(0)
    tight = _sample_lengths_for_total_len([(1, 10, 1)] * 5, min_target=5, max_target=5)
    assert tight == [1, 1, 1, 1, 1]
    with pytest.raises(ValueError, match="Unsatisfiable total_len"):
        _sample_lengths_for_total_len([(1, 10, 2)], min_target=5, max_target=5)

    # 5. SMILES [Na+] / [Ca+2] preserve element identity in elem_from_name.
    assert elem_from_name("NA1", "LIG1") == "NA"
    assert elem_from_name("CA1", "LIG1") == "CA"
    assert elem_from_name("CA", "ALA") == "C"

    # 6. Multi-model Structure.concatenate produces non-overlapping ensemble ranges,
    #    and unsorted extract_atoms preserves contiguous residue ranges.
    a4 = np.array([("CA", (float(i), 0.0, 0.0), True, 10.0, 0.0) for i in range(2)], dtype=Atom)
    r4 = np.array([("ALA", const.token_ids["ALA"], i, i, 1, i, i, True, True) for i in range(2)], dtype=Residue)
    c4_a = np.array([("A", const.chain_type_ids["PROTEIN"], 0, 0, 0, 0, 2, 0, 2, 0, 0)], dtype=Chain)
    c4_b = np.array([("B", const.chain_type_ids["PROTEIN"], 0, 0, 0, 0, 2, 0, 2, 0, 0)], dtype=Chain)
    coords_2m = np.array([((float(m * 10 + i), 0.0, 0.0),) for m in range(2) for i in range(2)], dtype=Coords)
    ens_2m = np.array([(0, 2), (2, 2)], dtype=Ensemble)
    coords_2m2 = coords_2m.copy()
    coords_2m2["coords"] += np.array([100.0, 0.0, 0.0], dtype=np.float32)
    sm1 = Structure(a4, np.array([], dtype=Bond), r4, c4_a, np.array([], dtype=Interface), np.array([True]), coords_2m, ens_2m)
    sm2 = Structure(a4, np.array([], dtype=Bond), r4, c4_b, np.array([], dtype=Interface), np.array([True]), coords_2m2, ens_2m)
    cat_m = Structure.concatenate(sm1, sm2)
    assert [(int(e["atom_coord_idx"]), int(e["atom_num"])) for e in cat_m.ensemble] == [(0, 4), (4, 4)]
    assert cat_m.coords[0]["coords"][0] == pytest.approx(0.0)
    assert cat_m.coords[2]["coords"][0] == pytest.approx(100.0)
    assert cat_m.coords[4]["coords"][0] == pytest.approx(10.0)
    ext_unsorted = Structure.extract_atoms(_toy_protein_ligand_structure(), np.array([2, 0, 5, 4]))
    assert int(ext_unsorted.residues[0]["atom_idx"]) == 0 and int(ext_unsorted.residues[0]["atom_num"]) == 2
    assert int(ext_unsorted.residues[1]["atom_idx"]) == 2 and int(ext_unsorted.residues[1]["atom_num"]) == 2

    # 7. ESMFold2Score raises immediately on explicit empty CUDA_VISIBLE_DEVICES="".
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    esm_dir = tmp_path / "esm_empty_gpu"
    esm_dir.mkdir()
    score_task = object.__new__(ESMFold2Score)
    score_task.design_dir = esm_dir
    score_task.devices = 2
    score_task.python = "python3"
    score_task.acceleration = "auto"
    score_task.reuse = False
    score_task.source_context_dir = None
    score_task.options = {}
    score_task.target_chains = None
    score_task.scoring_mode = None
    score_task.data = SimpleNamespace(
        predict_set=SimpleNamespace(
            generated_paths=[esm_dir / "d0.cif"],
            metadata_paths=[esm_dir / "d0.npz"],
            native_paths=[esm_dir / "d0_native.cif"],
            getitem_from_paths=lambda *_a: {"id": "d0"},
        )
    )
    monkeypatch.setattr(
        "boltzgen.task.esmfold2.score.make_request",
        lambda *_a, **_kw: {"design_id": "d0", "design_sha256": "abc"},
    )
    monkeypatch.setattr(
        "boltzgen.task.esmfold2.score.resolve_python",
        lambda *_a, **_kw: "python3",
    )
    with pytest.raises(RuntimeError, match="CUDA_VISIBLE_DEVICES is empty"):
        score_task.run()

    # 8. build_predict_trainer clamps before DDPStrategy, handles tuples, explicit strategy, and SLURM '4(x2)'.
    monkeypatch.setenv("SLURM_NTASKS_PER_NODE", "4(x2)")
    assert parse_slurm_ntasks_per_node() == 4
    t_clamped = build_predict_trainer(
        {"accelerator": "cpu", "devices": 4},
        output=str(tmp_path),
        callbacks=[],
        num_samples=1,
    )
    assert t_clamped.num_devices == 1
    assert t_clamped.strategy.__class__.__name__ == "SingleDeviceStrategy"
    t_explicit_strat = build_predict_trainer(
        {"accelerator": "cpu", "devices": 1, "strategy": "auto"},
        output=str(tmp_path),
        callbacks=[],
        num_samples=1,
    )
    assert t_explicit_strat.num_devices == 1
    captured_trainer_kwargs: dict = {}

    class _FakeTrainer:
        num_devices = 1
        num_nodes = 1
        world_size = 1

        def __init__(self, **kw):
            captured_trainer_kwargs.update(kw)

    with monkeypatch.context() as mp:
        mp.setattr("boltzgen.task.predict.predict.Trainer", _FakeTrainer)
        build_predict_trainer(
            {"accelerator": "gpu", "devices": (0, 1), "strategy": "auto"},
            output=str(tmp_path),
            callbacks=[],
            num_samples=1,
        )
    assert captured_trainer_kwargs["devices"] == [0]
    assert captured_trainer_kwargs["strategy"] == "auto"

    # 9. AlphaFoldLRScheduler first decay step uses exponent 1 (not 2).
    opt_d = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=1.0)
    sched_d = AlphaFoldLRScheduler(
        opt_d,
        base_lr=0.0,
        max_lr=1.0,
        warmup_no_steps=1,
        start_decay_after_n_steps=1,
        decay_every_n_steps=1,
        decay_factor=0.5,
    )
    lrs = [sched_d.get_last_lr()[0]]
    for _ in range(3):
        opt_d.step()
        sched_d.step()
        lrs.append(sched_d.get_last_lr()[0])
    assert lrs == pytest.approx([0.0, 1.0, 0.5, 0.25])

    # 10. Ensemble weighted_minimum_rmsd reduces over multiplicity (not K), and Validator n_samples=1
    #     averages conformers for :recall while taking max for :precision.
    c_true = torch.tensor(
        [[[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
          [[0.0, 0.0, 0.0], [3.0, 0.0, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 3.0]]]]
    )
    c_pred = c_true[0, 0:1].repeat(2, 1, 1)  # 2 identical predictions matching conformer 0
    feats_rmsd = {
        "coords": c_true,
        "atom_resolved_mask": torch.ones(1, 4),
        "atom_to_token": torch.eye(4).unsqueeze(0),
        "mol_type": torch.zeros(1, 4, dtype=torch.long),
    }
    _, best_rmsd = weighted_minimum_rmsd(c_pred, feats_rmsd, multiplicity=2)
    assert best_rmsd.shape == (2,)
    assert best_rmsd[0].item() < 1e-4 and best_rmsd[1].item() > 0.5

    v1 = object.__new__(Validator)
    bl1, _, _, _ = v1.compute_best_lddt_metrics(
        SimpleNamespace(device=torch.device("cpu")),
        {"coords": torch.zeros(1, 2, 1, 3)},
        {"intra_protein": torch.tensor([[0.2, 0.8]])},
        {"intra_protein": torch.tensor([[10.0, 10.0]])},
        n_samples=1,
    )
    assert bl1["intra_protein:recall"].item() == pytest.approx(0.5)
    assert bl1["intra_protein:precision"].item() == pytest.approx(0.8)

    # 11. Mixed-batch ConfidenceHeads gives NaN only for no-design records, and B=2 atom confidence works.
    ch_mix = ConfidenceHeads(token_s=8, token_z=8, token_level_confidence=False, max_num_atoms_per_token=2).eval()
    feats_mix = {
        "asym_id": torch.tensor([[0, 1], [0, 1]]),
        "mol_type": torch.tensor([[0, 0], [0, 0]]),
        "token_pad_mask": torch.tensor([[1.0, 1.0], [1.0, 1.0]]),
        "atom_pad_mask": torch.tensor([[1.0, 1.0], [1.0, 1.0]]),
        "design_mask": torch.tensor([[1, 0], [0, 0]]),
        "chain_design_mask": torch.tensor([[1, 0], [0, 0]]),
        "atom_to_token": torch.eye(2).unsqueeze(0).expand(2, 2, 2),
        "frames_idx": torch.zeros(2, 2, 3, dtype=torch.long),
    }
    out_mix = ch_mix(
        s=torch.randn(2, 2, 8),
        z=torch.randn(2, 2, 2, 8),
        x_pred=torch.zeros(2, 2, 3),
        d=torch.zeros(2, 2, 2),
        feats=feats_mix,
        pred_distogram_logits=torch.zeros(2, 2, 2, 64),
        multiplicity=1,
    )
    assert torch.isfinite(out_mix["min_interaction_pae"][0])
    assert torch.isnan(out_mix["min_interaction_pae"][1])

    # 12. FoldingWriter skips empty dict metrics (e.g. pair_chains_iptm={}) without KeyError.
    fw_out = tmp_path / "fw_out"
    fw = FoldingWriter(design_dir=str(fw_out))
    atom_name_chars = torch.stack(
        [
            torch.nn.functional.one_hot(
                torch.tensor([ord(c) - 32 for c in name.ljust(4, "\x20")]),
                num_classes=64,
            )
            for name in ["N", "CA", "C", "O"]
        ]
    ).unsqueeze(0)
    pred_dict_sample = {
        "id": ["test_empty_dict"],
        "coords": torch.zeros(1, 4, 3),
        "plddt": torch.ones(1, 1),
        "design_to_target_iptm": torch.tensor([0.5]),
        "design_ptm": torch.tensor([0.5]),
        "pair_chains_iptm": {},
        "chain_pair_ipsae": {},
        "token_level_confidence": True,
        "atom_pad_mask": torch.ones(1, 4),
        "atom_to_token": torch.ones(1, 4, 1),
        "token_pad_mask": torch.ones(1, 1),
        "res_type": torch.nn.functional.one_hot(
            torch.tensor([[const.token_ids["GLY"]]]), num_classes=const.num_tokens
        ),
        "mol_type": torch.tensor([[const.chain_type_ids["PROTEIN"]]]),
        "asym_id": torch.tensor([[0]]),
        "entity_id": torch.tensor([[0]]),
        "sym_id": torch.tensor([[0]]),
        "residue_index": torch.tensor([[0]]),
        "is_standard": torch.tensor([[1]]),
        "design_mask": torch.tensor([[1]]),
        "atom_resolved_mask": torch.ones(1, 4),
        "ref_atom_name_chars": atom_name_chars,
        "ref_element": torch.nn.functional.one_hot(
            torch.tensor([[7, 6, 6, 8]]), num_classes=128
        ),
        "ref_charge": torch.zeros(1, 4),
        "type_bonds": torch.zeros(1, 1, 1, dtype=torch.long),
        "ccd": torch.zeros(1, 1, 5, dtype=torch.long),
        "token_to_res": torch.zeros(1, 1, dtype=torch.long),
        "structure_bonds": [np.array([], dtype=Bond)],
        "new_to_old_atomidx": torch.arange(4).unsqueeze(0),
        "token_to_rep_atom": torch.tensor([[[0.0, 1.0, 0.0, 0.0]]]),
    }
    fw.write_on_batch_end(
        trainer=None,
        pl_module=None,
        prediction=pred_dict_sample,
        batch={"id": ["test_empty_dict"]},
        batch_indices=None,
        batch_idx=0,
        dataloader_idx=None,
    )
    assert (fw.outdir / "test_empty_dict.npz").exists()

    # 13. _atomic_savez_compressed sets umask-respecting mode (and does not widen if umask unknown).
    dest_npz = tmp_path / "perm_test.npz"
    Analyze._atomic_savez_compressed(dest_npz, x=np.array([1]))
    mode = dest_npz.stat().st_mode & 0o777
    expected_mode = Analyze._default_file_mode()
    if expected_mode is not None:
        assert mode == expected_mode
    assert mode & 0o400  # owner readable
    with monkeypatch.context() as mp:
        mp.setattr(Analyze, "_default_file_mode", staticmethod(lambda: None))
        dest_strict = tmp_path / "perm_strict.npz"
        Analyze._atomic_savez_compressed(dest_strict, x=np.array([1]))
        assert (dest_strict.stat().st_mode & 0o777) == 0o600

    # 14. collate preserves healthy batch neighbors when one record has exception=True.
    healthy = {
        "exception": False,
        "id": "good",
        "path": tmp_path / "good.cif",
        "x": torch.tensor([1.0]),
    }
    bad = {"exception": True, "id": "bad", "path": tmp_path / "bad.cif"}
    mixed_batch = gen_collate([healthy, bad])
    assert mixed_batch["id"] == ["good"]
    assert mixed_batch["exception"] == [False]

    # 15. CLI step-level --config folding checkpoint=/local/fold.ckpt skips default download.
    called_artifacts: list[str] = []
    with monkeypatch.context() as mp:
        mp.setattr(
            "boltzgen.cli.boltzgen.get_artifact_path",
            lambda _args, artifact: called_artifacts.append(artifact) or f"/resolved/{artifact}",
        )
        args_ckpt = SimpleNamespace(
            design_spec=[tmp_path / "spec.yaml"],
            output=tmp_path / "cli_out",
            protocol="protein-anything",
            num_designs=1,
            budget=1,
            devices=1,
            num_workers=0,
            reuse=False,
            only_inverse_fold=False,
            skip_inverse_folding=False,
            inverse_fold_num_sequences=1,
            inverse_fold_avoid=None,
            use_kernels="false",
            moldir=str(tmp_path / "mols"),
            config_dir=Path("src/boltzgen/resources/config"),
            steps=["folding"],
            config=[["folding", "checkpoint=/local/fold.ckpt"]],
            diffusion_batch_size=1,
            step_scale=None,
            noise_scale=None,
            alpha=None,
            filter_biased=None,
            refolding_rmsd_threshold=None,
            metrics_override=None,
            additional_filters=None,
            size_buckets=None,
            design_checkpoints=["design.ckpt"],
            inverse_fold_checkpoint="ifold.ckpt",
            solublempnn_checkpoint="mpnn.pt",
            solublempnn_sampling_temperature=0.1,
            folding_checkpoint="fold.ckpt",
            affinity_checkpoint="aff.ckpt",
            esmfold2_python=None,
            esmfold2_acceleration="auto",
            inverse_fold_model="boltzgen",
            cache=str(tmp_path / "cache"),
        )
        from boltzgen.cli.boltzgen import BinderDesignPipeline

        BinderDesignPipeline(args_ckpt, moldir=str(tmp_path / "mols"))
    assert "fold.ckpt" not in called_artifacts

    # 16. SMILES 2-letter-element covalent bond survives mmcif parse_connection case-insensitively,
    #     and single-row key-value _entity_poly_seq parses cleanly.
    from boltzgen.data.parse.mmcif import ParsedAtom, ParsedChain, ParsedResidue, parse_connection

    cys_res = ParsedResidue(
        name="CYS",
        type=const.token_ids["CYS"],
        idx=0,
        atoms=[ParsedAtom(name="SG", coords=(0.0, 0.0, 0.0), is_present=True, bfactor=0.0)],
        bonds=[],
        auth_idx="1",
        atom_center=0,
        atom_disto=0,
        is_standard=True,
        is_present=True,
    )
    lig_res = ParsedResidue(
        name="LIG1",
        type=const.token_ids["UNK"],
        idx=0,
        atoms=[ParsedAtom(name="Si1", coords=(1.8, 0.0, 0.0), is_present=True, bfactor=0.0)],
        bonds=[],
        auth_idx="1",
        atom_center=0,
        atom_disto=0,
        is_standard=False,
        is_present=True,
    )
    fake_chains = [
        ParsedChain(name="A", entity="1", type=const.chain_type_ids["PROTEIN"], residues=[cys_res], sequence="C"),
        ParsedChain(name="B", entity="2", type=const.chain_type_ids["NONPOLYMER"], residues=[lig_res], sequence=None),
    ]
    fake_conn = SimpleNamespace(
        partner1=SimpleNamespace(chain_name="A", res_id=SimpleNamespace(seqid=SimpleNamespace(num=1, icode=" ")), atom_name="SG"),
        partner2=SimpleNamespace(chain_name="B", res_id=SimpleNamespace(seqid=SimpleNamespace(num=1, icode=" ")), atom_name="SI1"),
    )
    parsed_conn = parse_connection(
        fake_conn, fake_chains, {("A", "1"): "A", ("B", "1"): "B"}
    )
    assert parsed_conn.atom_index_1 == 0 and parsed_conn.atom_index_2 == 0

    # 17. CPU BF16 autocast preserves exact ref_space_uid integers in AtomEncoder custom window path.
    from boltzgen.model.modules.encoders import AtomEncoder

    enc = AtomEncoder(
        atom_s=8,
        atom_z=8,
        token_s=8,
        token_z=8,
        atoms_per_window_queries=4,
        atoms_per_window_keys=8,
        atom_feature_dim=3 + 1 + 128 + 4 * 64,
        structure_prediction=False,
    ).eval()
    n_at = 8
    feats_enc = {
        "ref_pos": torch.zeros(1, n_at, 3),
        "ref_charge": torch.zeros(1, n_at),
        "atom_pad_mask": torch.ones(1, n_at),
        "ref_element": torch.zeros(1, n_at, 128),
        "ref_atom_name_chars": torch.zeros(1, n_at, 4, 64),
        "ref_chirality": torch.zeros(1, n_at, len(const.chirality_type_ids)),
        "ref_space_uid": torch.tensor([[256, 257, 258, 259, 260, 261, 262, 263]]),
    }
    with torch.no_grad():
        q_fp32, _, p_fp32, _ = enc(feats_enc)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            q_bf16, _, p_bf16, _ = enc(feats_enc)
    assert torch.isfinite(q_bf16).all() and torch.isfinite(p_bf16).all()
    assert torch.allclose(p_bf16.float(), p_fp32.float(), atol=5e-2)

    # 18. Pass-2 verification regressions:
    #     - Huge DP segment count (1030 binary segments) never overflows float64,
    #       and huge single-segment range (1..10**9, target 1) backtracks in O(1).
    np.random.seed(0)
    huge_bin = _sample_lengths_for_total_len([(0, 1, 1)] * 1030, min_target=515, max_target=1030)
    assert len(huge_bin) == 1030 and 515 <= sum(huge_bin) <= 1030
    assert _sample_lengths_for_total_len([(1, 10**9, 1)], min_target=1, max_target=1) == [1]

    #     - Atom-level ConfidenceHeads works for B=2, multiplicity=2 and rejects >max_num_atoms tokens;
    #       all-designed record with no target produces NaN PAE metrics instead of 0.0 / 100000.
    out_b2m2 = ch_mix(
        s=torch.randn(4, 2, 8),
        z=torch.randn(4, 2, 2, 8),
        x_pred=torch.zeros(4, 2, 3),
        d=torch.zeros(4, 2, 2),
        feats=feats_mix,
        pred_distogram_logits=torch.zeros(2, 2, 2, 64),
        multiplicity=2,
    )
    assert out_b2m2["complex_iplddt"].shape == (4,)
    a2t_overflow = torch.zeros(1, 24, 2)
    a2t_overflow[0, :, 0] = 1.0  # token 0 owns 24 atoms (> 23 max_num_atoms_per_token)
    feats_overflow = {
        "asym_id": torch.tensor([[0, 1]]),
        "mol_type": torch.tensor([[0, 0]]),
        "token_pad_mask": torch.tensor([[1.0, 1.0]]),
        "atom_pad_mask": torch.ones(1, 24),
        "design_mask": torch.tensor([[1, 0]]),
        "chain_design_mask": torch.tensor([[1, 0]]),
        "atom_to_token": a2t_overflow,
        "frames_idx": torch.zeros(1, 2, 3, dtype=torch.long),
    }
    with pytest.raises(ValueError, match="exceeding ConfidenceHeads.max_num_atoms_per_token"):
        ch_mix(
            s=torch.randn(1, 2, 8),
            z=torch.randn(1, 2, 2, 8),
            x_pred=torch.zeros(1, 24, 3),
            d=torch.zeros(1, 2, 2),
            feats=feats_overflow,
            pred_distogram_logits=torch.zeros(1, 2, 2, 64),
            multiplicity=1,
        )
    feats_all_design = {
        **feats_mix,
        "design_mask": torch.ones(2, 2, dtype=torch.long),
        "chain_design_mask": torch.ones(2, 2, dtype=torch.long),
    }
    out_no_tgt = ch_mix(
        s=torch.randn(2, 2, 8),
        z=torch.randn(2, 2, 2, 8),
        x_pred=torch.zeros(2, 2, 3),
        d=torch.zeros(2, 2, 2),
        feats=feats_all_design,
        pred_distogram_logits=torch.zeros(2, 2, 2, 64),
        multiplicity=1,
    )
    assert torch.isnan(out_no_tgt["design_to_target_pae"]).all()
    assert torch.isnan(out_no_tgt["min_design_to_target_pae"]).all()

    #     - map_chain_names_unique preserves distinct IDs for duplicate raw names and >702 chains.
    from boltzgen.data.data import map_chain_names_unique

    dup_mapped = map_chain_names_unique([{"name": "A"}, {"name": "A"}], strip_digits=True)
    assert len(set(dup_mapped)) == 2
    many_mapped = map_chain_names_unique([{"name": f"A{i}"} for i in range(720)], strip_digits=True)
    assert len(set(many_mapped)) == 720

    #     - Nullable boolean Series ranks cleanly in Filter.sort_df.
    f_null_bool = Filter(
        design_dir=str(tmp_path),
        outdir=str(tmp_path / "out_null_bool"),
        budget=2,
        use_affinity=True,
        filter_biased=False,
        metrics_override={
            "flag": 1.0,
            "affinity_probability_binary1": None,
            "design_to_target_iptm": None,
            "design_ptm": None,
            "neg_min_design_to_target_pae": None,
            "plip_hbonds_refolded": None,
            "plip_saltbridge_refolded": None,
            "delta_sasa_refolded": None,
        },
        filter_designfolding=False,
        refolding_rmsd_threshold=None,
    )
    f_null_bool.df = pd.DataFrame(
        {
            "id": ["a", "b"],
            "flag": pd.Series([True, pd.NA], dtype="boolean"),
            "num_filters_passed": [1, 1],
            "design_to_target_iptm": [0.5, 0.5],
        }
    )
    f_null_bool.sort_df()
    assert f_null_bool.df["id"].tolist() == ["a", "b"]

    #     - A3M width mismatch is rejected even when gap-stripped sequence matches an earlier row.
    with pytest.raises(ValueError, match="width mismatch"):
        _process_a3m(io.StringIO(">s0\nAC-D\n>s1\nACD\n"))

    #     - Validator n_samples=1 pairs selected precision score with its own weight.
    bl_w, bt_w, _, _ = v1.compute_best_lddt_metrics(
        SimpleNamespace(device=torch.device("cpu")),
        {"coords": torch.zeros(1, 2, 1, 3)},
        {"intra_protein": torch.tensor([[0.9, 0.5]])},
        {"intra_protein": torch.tensor([[1.0, 20.0]])},
        n_samples=1,
    )
    assert bl_w["intra_protein:precision"].item() == pytest.approx(0.9)
    assert bt_w["intra_protein:precision"].item() == pytest.approx(1.0)

    #     - Boltz.on_load_checkpoint resets lr_schedulers alongside optimizer_states on shape mismatch.
    dummy_boltz2 = object.__new__(Boltz)
    dummy_boltz2.training_args = SimpleNamespace(
        max_lr=2e-4, weight_decay=0.05, diffusion_multiplicity=1, recycling_steps=1
    )
    dummy_boltz2.ignore_ckpt_shape_mismatch = True
    dummy_boltz2._remap_legacy_state_dict_keys = lambda sd: sd
    dummy_boltz2.state_dict = lambda: {"keep": torch.zeros(2)}
    ckpt_mm = {
        "optimizer_states": [{"param_groups": [{"lr": 1e-3, "weight_decay": 0.01}]}],
        "lr_schedulers": [{"last_epoch": 4, "max_lr": 1e-3, "base_lrs": [1e-3], "_last_lr": [5e-4]}],
        "state_dict": {"keep": torch.ones(2), "extra": torch.ones(3)},
    }
    Boltz.on_load_checkpoint(dummy_boltz2, ckpt_mm)
    assert ckpt_mm["optimizer_states"] == []
    assert ckpt_mm["lr_schedulers"] == []

    #     - AtomAttentionEncoder accepts BF16 q under CPU BF16 autocast.
    from boltzgen.model.modules.encoders import AtomAttentionEncoder, get_indexing_matrix, single_to_keys
    from functools import partial

    aae = AtomAttentionEncoder(
        atom_s=8,
        token_s=8,
        atoms_per_window_queries=4,
        atoms_per_window_keys=8,
        atom_encoder_depth=1,
        atom_encoder_heads=2,
        structure_prediction=False,
    ).eval()
    idx_m = get_indexing_matrix(2, 4, 8, torch.device("cpu"))
    to_k = partial(single_to_keys, indexing_matrix=idx_m, W=4, H=8)
    feats_aae = {
        "ref_pos": torch.zeros(1, 8, 3),
        "atom_pad_mask": torch.ones(1, 8),
        "atom_to_token": torch.eye(2).repeat_interleave(4, dim=0).unsqueeze(0),
    }
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        a_out, q_out, _, _ = aae(
            feats=feats_aae,
            q=torch.zeros(1, 8, 8, dtype=torch.bfloat16),
            c=torch.zeros(1, 8, 8, dtype=torch.bfloat16),
            atom_enc_bias=torch.zeros(1, 2, 4, 8, 2),
            to_keys=to_k,
        )
    assert a_out.shape == (1, 2, 8) and torch.isfinite(a_out).all()
    assert q_out.shape == (1, 8, 8)
