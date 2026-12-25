"""
Preprocessing round-trip: SMILES to HDF5 to graph and back to SMILES.

Every training target and every generated molecule passes through
``PreprocessingGraph`` (SMILES to node and edge tensors) and ``graph_to_mol``
(tensors back to an RDKit Mol). A lossy round trip trains the model on a
corrupted target and measures its validity against the wrong molecule, and
shows up only as poor samples much later, so these tests assert exact chemical
identity rather than mere parseability.
"""

import subprocess
import sys
from collections import namedtuple
from pathlib import Path

import h5py
import numpy as np
import pytest
import yaml
from rdkit import Chem, RDLogger
from rdkit.Chem.rdchem import BondType

REPO_ROOT = Path(__file__).resolve().parent.parent
_GRAPHINVENT = REPO_ROOT / "src/graphinvent"
if str(_GRAPHINVENT) not in sys.path:
    sys.path.insert(0, str(_GRAPHINVENT))

RDLogger.DisableLog("rdApp.*")


def _make_constants(
    use_chirality: bool = False,
    max_n_nodes: int = 30,
    use_dative_bonds: bool = False,
):
    """
    Minimal constants namedtuple covering the vocabulary these molecules need.

    Kept independent of ``parameters.config`` so the tests need no dataset and
    no job directory.
    """
    atom_types = ["C", "N", "O", "S", "Cl", "F"]
    if use_dative_bonds:
        atom_types = sorted(atom_types + ["Fe", "Zn"])
    formal_charge = [-1, 0, 1]
    imp_H = [0, 1, 2, 3]
    chirality = ["None", "R", "S"]

    n_atom_types = len(atom_types)
    n_formal_charge = len(formal_charge)
    n_imp_H = len(imp_H)
    n_chirality = len(chirality) if use_chirality else 0
    n_node_features = n_atom_types + n_formal_charge + n_imp_H + n_chirality

    bondtype_to_int = {
        BondType.SINGLE: 0,
        BondType.DOUBLE: 1,
        BondType.TRIPLE: 2,
        BondType.AROMATIC: 3,
    }
    if use_dative_bonds:
        bondtype_to_int[BondType.DATIVE] = len(bondtype_to_int)
    n_edge_features = len(bondtype_to_int)

    dim_f_add = [max_n_nodes, n_atom_types, n_formal_charge, n_imp_H]
    if use_chirality:
        dim_f_add.append(n_chirality)
    dim_f_add.append(n_edge_features)
    dim_f_conn = [max_n_nodes, n_edge_features]

    values = {
        "atom_types": atom_types,
        "formal_charge": formal_charge,
        "imp_H": imp_H,
        "chirality": chirality,
        "n_atom_types": n_atom_types,
        "n_formal_charge": n_formal_charge,
        "n_imp_H": n_imp_H,
        "n_chirality": n_chirality,
        "n_node_features": n_node_features,
        "n_edge_features": n_edge_features,
        "bondtype_to_int": bondtype_to_int,
        "int_to_bondtype": {v: k for k, v in bondtype_to_int.items()},
        "max_n_nodes": max_n_nodes,
        "use_aromatic_bonds": True,
        "use_dative_bonds": use_dative_bonds,
        "dative_acceptors": frozenset(
            {"Fe", "Co", "Ni", "Zn", "Cu", "Mn", "Ru", "Pd", "Pt", "Ga"}
        ),
        "use_canon": True,
        "use_chirality": use_chirality,
        "use_explicit_H": False,
        "ignore_H": False,
        "decoding_route": "bfs",
        "dim_f_add": dim_f_add,
        "dim_f_conn": dim_f_conn,
        "device": "cpu",
    }
    return namedtuple("CONSTANTS", values)(**values)


@pytest.fixture(scope="module")
def constants():
    return _make_constants(use_chirality=False)


@pytest.fixture(scope="module")
def chiral_constants():
    return _make_constants(use_chirality=True)


def _roundtrip(constants, smiles: str) -> str:
    from MolecularGraph import PreprocessingGraph

    graph = PreprocessingGraph(constants=constants, molecule=Chem.MolFromSmiles(smiles))
    return graph.get_smiles()


# ---------------------------------------------------------------------------
# Hydrogen bookkeeping
# ---------------------------------------------------------------------------


class TestHydrogenRoundTrip:
    """
    The implicit-H count is a node feature, so decoding has to restore it.

    Writing it to the private `_TotalNumHs` property, as the decoder once did,
    has no effect: RDKit never reads that property, so the count was discarded
    and any aromatic ring whose kekulisation depends on an N-H failed to
    sanitise and was scored invalid.
    """

    @pytest.mark.parametrize(
        "smiles",
        [
            "c1cc[nH]c1",  # pyrrole
            "c1c[nH]cn1",  # imidazole
            "c1ccc2[nH]ccc2c1",  # indole
            "c1cc[nH]n1",  # pyrazole
        ],
    )
    def test_aromatic_nh_heterocycles_survive(self, constants, smiles):
        result = _roundtrip(constants, smiles)
        assert result is not None, f"{smiles} decoded to None"
        assert Chem.MolFromSmiles(result) is not None, f"{smiles} -> unparseable"
        assert Chem.CanonSmiles(result) == Chem.CanonSmiles(smiles)

    @pytest.mark.parametrize(
        "smiles",
        ["CCO", "c1ccccc1", "CC(=O)Oc1ccccc1C(=O)O", "Cn1cnc2c1c(=O)n(C)c(=O)n2C"],
    )
    def test_common_molecules_survive(self, constants, smiles):
        assert Chem.CanonSmiles(_roundtrip(constants, smiles)) == Chem.CanonSmiles(
            smiles
        )


# ---------------------------------------------------------------------------
# Stereochemistry
# ---------------------------------------------------------------------------


class TestChiralityRoundTrip:
    """
    With ``use_chirality`` the R/S state occupies a one-hot segment of every
    node feature vector, tripling the size of the f_add tensor.  If decoding
    discards it the model pays that cost to learn a target it cannot express,
    and the two enantiomers become the same molecule.
    """

    @pytest.mark.parametrize(
        "smiles",
        [
            "C[C@H](N)C(=O)O",
            "C[C@@H](N)C(=O)O",
            # hydroxyproline fragment: the VHL-ligand core of many degraders
            "O[C@@H]1C[C@H](N)CN1C(=O)C",
        ],
    )
    def test_stereocenters_are_preserved(self, chiral_constants, smiles):
        result = _roundtrip(chiral_constants, smiles)
        assert Chem.CanonSmiles(result) == Chem.CanonSmiles(smiles)

    def test_enantiomers_do_not_collapse(self, chiral_constants):
        r = _roundtrip(chiral_constants, "C[C@H](N)C(=O)O")
        s = _roundtrip(chiral_constants, "C[C@@H](N)C(=O)O")
        assert Chem.CanonSmiles(r) != Chem.CanonSmiles(s)


# ---------------------------------------------------------------------------
# Node ordering
# ---------------------------------------------------------------------------


class TestCanonicalOrdering:
    def test_equivalent_smiles_give_identical_graphs(self, constants):
        """
        ``use_canon`` exists so that the decoding route depends on the molecule
        rather than on how its SMILES happened to be written.  The traversal
        previously started from ``atom_ranking[0]`` -- the canonical *rank of
        atom 0*, used as a node *index* -- and de-duplicated its frontier with
        ``set()``, which discarded the ranking it had just computed.
        """
        from MolecularGraph import PreprocessingGraph

        variants = [
            "CC(=O)Oc1ccccc1C(=O)O",
            "OC(=O)c1ccccc1OC(C)=O",
            "c1ccc(C(=O)O)c(OC(C)=O)c1",
        ]
        graphs = [
            PreprocessingGraph(constants=constants, molecule=Chem.MolFromSmiles(v))
            for v in variants
        ]
        for i in range(1, len(graphs)):
            assert np.array_equal(
                graphs[0].node_features, graphs[i].node_features
            ), f"node features differ for variant {i}"
            assert np.array_equal(
                graphs[0].edge_features, graphs[i].edge_features
            ), f"edge features differ for variant {i}"


# ---------------------------------------------------------------------------
# Inputs the representation cannot encode
# ---------------------------------------------------------------------------


class TestDisconnectedGraphs:
    def test_multifragment_input_raises(self, constants):
        """
        A salt has no single traversal order, and the BFS used to spin forever
        on one: the frontier emptied while nodes remained unvisited, so the
        whole preprocessing job hung with no error and no output.
        """
        from MolecularGraph import PreprocessingGraph

        with pytest.raises(ValueError, match="disconnected"):
            PreprocessingGraph(
                constants=constants, molecule=Chem.MolFromSmiles("CCO.Cl")
            )


# ---------------------------------------------------------------------------
# Decoding route
# ---------------------------------------------------------------------------


class TestHDF5RoundTrip:
    """
    The leg the tests above skip: the tensors the model actually trains on are
    the ones written to disk, not the ones held in memory.
    """

    def test_molecules_survive_the_hdf5(self, tmp_path):
        import torch
        from parameters import config

        dataset_dir = tmp_path / "dataset"
        dataset_dir.mkdir()
        source = REPO_ROOT / "data/datasets/dev_zinc/dev_zinc.smi"
        molecules = [line for line in source.read_text().splitlines() if line.strip()][
            :30
        ]
        (dataset_dir / "molecules.smi").write_text("\n".join(molecules) + "\n")
        job_dir = tmp_path / "exp" / "jobs" / "preprocess"
        job_dir.mkdir(parents=True)
        (job_dir / "config.yaml").write_text(
            yaml.safe_dump(
                {
                    "job_type": "preprocess",
                    "dataset_dir": str(dataset_dir),
                    "smiles_file": str(dataset_dir / "molecules.smi"),
                    "batch_size": 100,
                    # 17 of these 30 molecules carry a stereocenter. Without
                    # this the representation cannot express one, so the round
                    # trip would be lossless only because both sides were
                    # flattened, which is not what this test claims to check.
                    "use_chirality": True,
                    "seed": 1,
                }
            )
        )
        subprocess.run(
            [sys.executable, "submit.py", str(job_dir)],
            cwd=REPO_ROOT,
            check=True,
            capture_output=True,
        )

        split_dir = dataset_dir / "split_scaffold"
        recorded = yaml.safe_load((split_dir / "preprocessing.yaml").read_text())
        job_constants = config.derive(
            {
                **yaml.safe_load((REPO_ROOT / "config/defaults.yaml").read_text()),
                **{k: v for k, v in recorded.items() if k not in ("split", "run_info")},
                "job_type": "generate",
                "dataset_dir": str(dataset_dir),
                "job_dir": str(dataset_dir),
            }
        )
        # Identical subgraphs are merged within a group and their action counts
        # added, so the terminate bit also marks partial subgraphs that happen
        # to equal another molecule's finished graph. Those decode to nothing,
        # which is why only the molecules that do decode are collected.
        from BlockDatasetLoader import HDFDataset
        from MolecularGraph import GenerationGraph

        dataset = HDFDataset(str(split_dir / "train.h5"))
        all_nodes, all_edges, all_action_probs = dataset[:]
        complete = (all_action_probs[:, -1] > 0).numpy()
        nodes = all_nodes.numpy()[complete]
        edges = all_edges.numpy()[complete]

        decoded = set()
        for node_features, edge_features in zip(nodes, edges):
            graph = GenerationGraph(
                constants=job_constants,
                molecule=None,
                node_features=torch.from_numpy(node_features).float(),
                edge_features=torch.from_numpy(edge_features).float(),
            )
            # The padding rows carry no atom type, so the real nodes are the
            # ones with a set bit.
            graph.n_nodes = int((node_features.sum(axis=1) > 0).sum())
            try:
                molecule = graph.graph_to_mol()
            except (ValueError, RuntimeError):
                continue
            smiles = Chem.MolToSmiles(molecule) if molecule is not None else None
            if smiles:
                decoded.add(Chem.CanonSmiles(smiles))

        def without_bond_stereo(smiles: str) -> str:
            """Canonicalize at the level of chemistry the graph can express.

            The node and edge features carry atom chirality but no double-bond
            geometry, so a cis/trans assignment cannot survive the round trip
            by construction. Comparing a flattened decoded set against a
            reference that still carries E/Z would report a representation
            limit as data corruption.
            """
            molecule = Chem.MolFromSmiles(smiles)
            for bond in molecule.GetBonds():
                if bond.GetStereo() != Chem.BondStereo.STEREONONE:
                    bond.SetStereo(Chem.BondStereo.STEREONONE)
            return Chem.MolToSmiles(molecule)

        expected = {
            without_bond_stereo(line.split("\t")[0].strip())
            for line in (split_dir / "train.smi").read_text().splitlines()
            if line.strip() and not line.startswith("SMILES")
        }
        decoded = {without_bond_stereo(s) for s in decoded}
        assert expected <= decoded, (
            f"{len(expected - decoded)} training molecules did not survive "
            "the HDF5 round trip"
        )

        # Every row is a row something wrote. `preprocess` writes each group at
        # the number of rows already written, while `get_subgraphs` flushes only
        # on a molecule boundary and so returns a group slightly larger than
        # `batch_size`. Writing at the loop's multiple of `batch_size` instead
        # made each group overwrite the previous one's tail, and
        # `resize_datasets` then trimmed to the count of rows produced rather
        # than to the last row written -- so every split lost subgraphs off the
        # end of each group and gained a contiguous tail of rows nothing ever
        # wrote. The model trained on those as an empty graph with an all-zero
        # target, and `get_validation_likelihood` adds -log(1e-12) = 27.63 to
        # the NLL sum for each of them while counting nothing toward
        # `n_structures`, so `nll_train`, `nll_validation` and `nll_test` were
        # inflated too. Measured on the committed dev_zinc split before the
        # fix: 221 of 18,527 train rows, 42 of 2,367 validation and 16 of 2,381
        # test. Nothing raised, and the round-trip assertion above passes
        # either way, because the molecules that DID get written still decode.
        # --- the sparse store must reproduce the corpus exactly -----------
        #
        # `edges` and the action probabilities are stored as ragged entry
        # tables with one offset per row, appended group by group, and the
        # action counts of identical subgraphs are merged within a group. None
        # of that is visible in a single row: an offset that drifts by one at a
        # group boundary, or a count added to the wrong row, produces a file
        # that reads back cleanly and trains on subtly wrong targets. So this
        # compares the WHOLE split against the decoding routes recomputed from
        # the corpus -- every subgraph present, none extra, and the merged
        # action counts equal key for key.
        import numpy as np
        import parameters.load as load
        from BlockDatasetLoader import HDFDataset
        from MolecularGraph import PreprocessingGraph

        expected: dict = {}
        corpus = config.split_file(str(split_dir), "train")
        for mol in load.molecules(corpus):
            if mol is None:
                continue
            graph = PreprocessingGraph(constants=job_constants, molecule=mol)
            for (route_nodes, route_edges), action_probs in graph.get_decoding_route():
                key = (route_nodes.tobytes(), route_edges.tobytes())
                if key in expected:
                    expected[key] = expected[key] + action_probs
                else:
                    expected[key] = action_probs.astype(np.int64)

        stored_nodes, stored_edges, stored_apd = HDFDataset(
            str(split_dir / "train.h5")
        )[:]
        # Also verify on-the-fly zero-padding to a larger max_n_nodes produces
        # exact padded nodes/edges and remapped f_add / f_conn / f_term counts.
        src_ds = HDFDataset(str(split_dir / "train.h5"))
        pad_max = src_ds.max_n_nodes + 12
        pad_ds = HDFDataset(str(split_dir / "train.h5"), target_max_n_nodes=pad_max)
        pad_nodes, pad_edges, pad_apd = pad_ds[:]
        assert pad_nodes.shape[1] == pad_max
        assert pad_edges.shape[1:3] == (pad_max, pad_max)
        assert torch.equal(pad_nodes[:, : src_ds.max_n_nodes, :], stored_nodes)
        assert (pad_nodes[:, src_ds.max_n_nodes :, :] == 0).all()
        assert torch.equal(
            pad_edges[:, : src_ds.max_n_nodes, : src_ds.max_n_nodes, :], stored_edges
        )
        assert (pad_edges[:, src_ds.max_n_nodes :, :, :] == 0).all()
        assert (pad_edges[:, :, src_ds.max_n_nodes :, :] == 0).all()
        # Total action mass per row is preserved, f_add prefix matches, f_conn
        # shifts cleanly, and f_term moves to the last slot.
        f_add_src = src_ds.max_n_nodes * src_ds._f_add_elems
        f_add_pad = pad_max * src_ds._f_add_elems
        f_conn_src = src_ds.max_n_nodes * src_ds.n_edge_features
        assert torch.equal(pad_apd[:, :f_add_src], stored_apd[:, :f_add_src])
        assert (pad_apd[:, f_add_src:f_add_pad] == 0).all()
        assert torch.equal(
            pad_apd[:, f_add_pad : f_add_pad + f_conn_src],
            stored_apd[:, f_add_src : f_add_src + f_conn_src],
        )
        assert (pad_apd[:, f_add_pad + f_conn_src : -1] == 0).all()
        assert torch.equal(pad_apd[:, -1], stored_apd[:, -1])

        stored: dict = {}
        for row in range(len(stored_nodes)):
            key = (
                stored_nodes[row].numpy().astype(np.int8).tobytes(),
                stored_edges[row].numpy().astype(np.int8).tobytes(),
            )
            counts = stored_apd[row].numpy().astype(np.int64)
            stored[key] = stored.get(key, 0) + counts

        assert not set(stored) - set(expected), (
            f"{len(set(stored) - set(expected))} subgraphs in train.h5 do not "
            "appear in any decoding route of the corpus"
        )
        assert not set(expected) - set(stored), (
            f"{len(set(expected) - set(stored))} subgraphs of the corpus are "
            "missing from train.h5"
        )
        differing = [
            key for key in expected if not np.array_equal(expected[key], stored[key])
        ]
        assert not differing, (
            f"{len(differing)} subgraphs carry different merged action counts "
            "in train.h5 than their decoding routes produce"
        )

        for split in ("train", "valid", "test"):
            # An all-zero action probability vector is exactly a row with no
            # stored entries, so the offsets answer this directly: consecutive
            # equal offsets mean the writer never wrote that row.
            with h5py.File(split_dir / f"{split}.h5", "r") as f:
                offsets = f["action_probs_offset"][:]
                n_rows = f["nodes"].shape[0]
            assert len(offsets) == n_rows + 1, (
                f"{split}.h5 has {n_rows} rows but {len(offsets)} action "
                "probability offsets; there must be exactly one more offset "
                "than there are rows"
            )
            n_blank = int((offsets[1:] == offsets[:-1]).sum())
            assert n_blank == 0, (
                f"{n_blank} of {n_rows} rows of {split}.h5 carry an "
                "all-zero action probability vector, so they are rows the "
                "writer never wrote"
            )


class TestDecodingRoute:
    @pytest.mark.parametrize("smiles", ["CCO", "c1ccccc1", "CC(=O)Oc1ccccc1C(=O)O"])
    def test_route_length_matches_edge_count(self, constants, smiles):
        """One action per bond, plus the first atom and the terminate step."""
        from MolecularGraph import PreprocessingGraph

        graph = PreprocessingGraph(
            constants=constants, molecule=Chem.MolFromSmiles(smiles)
        )
        assert graph.get_decoding_route_length() == int(graph.get_n_edges()) + 2

    def test_first_state_is_terminate_on_the_full_graph(self, constants):
        """
        Index 0 of the route is the finished molecule paired with the terminate
        action; every later index is a truncation of it.
        """
        from MolecularGraph import PreprocessingGraph

        graph = PreprocessingGraph(
            constants=constants, molecule=Chem.MolFromSmiles("CCO")
        )
        _, action_probs = next(iter(graph.get_decoding_route()))
        assert action_probs[-1] == 1
        assert action_probs[:-1].sum() == 0


class TestDativeBonds:
    """
    A dative metal-ligand bond is DIRECTIONAL and the stored edge tensor is not,
    so the direction has to be reconstructed from the elements. These guard that
    reconstruction, in all three places that do it.

    The failure they catch is silent and was real: `MolecularGraph.graph_to_mol`
    oriented the bond and the two generators' own `_graph_to_mol` did not, so
    every generated metal complex whose metal happened to carry the lower atom
    index came back with its coordination reversed. `BondType.DATIVE`
    contributes valence to the atom it points AT, so a reversed bond makes the
    ligand hypervalent and the metal electron-poor, sanitizes without complaint,
    and is a different molecule. Nothing raises and no metric notices.
    """

    @staticmethod
    def _constants(max_n_nodes: int = 12):
        return _make_constants(use_dative_bonds=True, max_n_nodes=max_n_nodes)

    @staticmethod
    def _one_hot(constants, symbol, charge=0, n_h=0):
        import torch

        vector = torch.zeros(constants.n_node_features)
        vector[constants.atom_types.index(symbol)] = 1
        vector[len(constants.atom_types) + constants.formal_charge.index(charge)] = 1
        offset = len(constants.atom_types) + len(constants.formal_charge)
        vector[offset + constants.imp_H.index(n_h)] = 1
        return vector

    def _reconstruct(self, constants, donor_idx, metal_idx):
        """
        Build a three-atom graph by hand and reconstruct it through
        `MolecularGraph.graph_to_mol`, with the metal at the requested index.
        """
        import torch
        from MolecularGraph import GenerationGraph

        nodes = torch.zeros(constants.max_n_nodes, constants.n_node_features)
        edges = torch.zeros(
            constants.max_n_nodes, constants.max_n_nodes, constants.n_edge_features
        )
        single = constants.bondtype_to_int[BondType.SINGLE]
        dative = constants.bondtype_to_int[BondType.DATIVE]
        carbon = 3 - donor_idx - metal_idx  # the remaining index of {0, 1, 2}

        nodes[carbon] = self._one_hot(constants, "C", 0, 3)
        nodes[donor_idx] = self._one_hot(constants, "N", 0, 0)
        nodes[metal_idx] = self._one_hot(constants, "Fe", 0, 0)
        edges[carbon, donor_idx, single] = 1
        edges[donor_idx, carbon, single] = 1
        edges[donor_idx, metal_idx, dative] = 1
        edges[metal_idx, donor_idx, dative] = 1

        graph = GenerationGraph(
            constants=constants,
            molecule=None,
            node_features=nodes,
            edge_features=edges,
        )
        graph.n_nodes = 3
        return graph.graph_to_mol()

    @pytest.mark.parametrize("donor_idx,metal_idx", [(0, 1), (1, 0), (0, 2), (2, 0)])
    def test_direction_is_donor_to_metal_whatever_the_atom_order(
        self, donor_idx, metal_idx
    ):
        """
        The edge tensor is symmetric, so the atom indices carry no information
        about direction; the reconstruction has to read it off the elements.
        Both orders are tested because the bug only showed in one of them.
        """
        constants = self._constants()
        molecule = self._reconstruct(constants, donor_idx, metal_idx)
        dative = [
            (bond.GetBeginAtom().GetSymbol(), bond.GetEndAtom().GetSymbol())
            for bond in molecule.GetBonds()
            if bond.GetBondType() == BondType.DATIVE
        ]
        assert dative == [("N", "Fe")], (
            f"with donor at {donor_idx} and metal at {metal_idx} the dative bond "
            f"came back as {dative}; it must always point from the donor at the "
            "metal, because that is the direction RDKit assigns valence by"
        )

    def test_undecidable_dative_bond_raises_in_preprocessing(self):
        """
        A dative bond between two non-metals has no recoverable direction.
        Preprocessing raises on one, because a curated corpus containing it is a
        corpus error; the generators count it invalid instead, which is the
        policy difference `util.orient_dative_bond` exists to allow.
        """
        import torch
        from MolecularGraph import GenerationGraph

        constants = self._constants()
        nodes = torch.zeros(constants.max_n_nodes, constants.n_node_features)
        edges = torch.zeros(
            constants.max_n_nodes, constants.max_n_nodes, constants.n_edge_features
        )
        dative = constants.bondtype_to_int[BondType.DATIVE]
        nodes[0] = self._one_hot(constants, "C", 0, 3)
        nodes[1] = self._one_hot(constants, "N", 0, 0)
        edges[0, 1, dative] = 1
        edges[1, 0, dative] = 1

        graph = GenerationGraph(
            constants=constants,
            molecule=None,
            node_features=nodes,
            edge_features=edges,
        )
        graph.n_nodes = 2
        with pytest.raises(ValueError, match="direction cannot be recovered"):
            graph.graph_to_mol()

    def test_preprocessing_graph_round_trips_a_metal_complex(self):
        """
        SMILES is not the input format for a metal complex -- see
        `parameters.load` -- so the molecule is built directly and decomposed,
        and every state of its decoding route must reconstruct.
        """
        # Zn plus two pyridines is 13 heavy atoms.
        constants = self._constants(max_n_nodes=20)
        from MolecularGraph import PreprocessingGraph

        editable = Chem.RWMol()
        metal = editable.AddAtom(Chem.Atom("Zn"))
        for _ in range(2):
            pyridine = Chem.MolFromSmiles("c1ccncc1")
            offset = editable.GetNumAtoms()
            editable.InsertMol(pyridine)
            donor = next(
                a.GetIdx()
                for a in pyridine.GetAtoms()
                if a.GetSymbol() == "N" and a.GetIsAromatic()
            )
            editable.AddBond(offset + donor, metal, BondType.DATIVE)
        molecule = editable.GetMol()
        flags = Chem.SanitizeFlags.SANITIZE_ALL ^ Chem.SanitizeFlags.SANITIZE_KEKULIZE
        assert (
            Chem.SanitizeMol(molecule, sanitizeOps=flags, catchErrors=True)
            == Chem.SanitizeFlags.SANITIZE_NONE
        )

        graph = PreprocessingGraph(constants=constants, molecule=molecule)
        states = list(graph.get_decoding_route())
        assert len(states) == graph.get_decoding_route_length()

        # The full graph is state 0, and it must still carry both dative bonds.
        dative_channel = constants.bondtype_to_int[BondType.DATIVE]
        (_, first_edges), _ = states[0]
        assert int(first_edges[:, :, dative_channel].sum()) // 2 == 2, (
            "the two metal-ligand bonds did not survive into the stored edge "
            "tensor, which is the failure that reduced a cage corpus to "
            "disconnected ligands"
        )


# ---------------------------------------------------------------------------
# SDF corpora
#
# Justification for these four: `src/graphinvent/parameters/load.py` had NO test
# coverage of any kind, and on 2026-12-16 it was carrying two silent bugs that a
# round-trip assertion catches immediately. Both produced wrong graphs rather
# than errors, which is the failure class this whole file exists for.
#
#   1. `RemoveHs(sanitize=False)` deleted the hydrogen atoms without recomputing
#      implicit valence, so `GetTotalNumHs()` returned 0 for every heavy atom.
#      `imp_H` is a node feature, so benzene preprocessed as six carbons with no
#      hydrogens and nothing failed.
#   2. Sanitizing with aromaticity perception ON discarded the connection
#      table's own single/double pattern and replaced it with aromatic flags,
#      which `SDWriter` re-emits as MDL bond type 4. Reading that back needs a
#      Kekule structure to be re-derived and for a ring with an exocyclic =O
#      there may be none, so corpus -> split file -> graph was lossy: the corpus
#      kekulized cleanly while the split files written from it did not.
#
# The assertion that catches both is the same one the rest of this file makes:
# the two readers must agree on the molecule, not merely both return something.
# ---------------------------------------------------------------------------


def _write_sdf(path: Path, smiles_list) -> None:
    """Write `smiles_list` to an SDF with explicit hydrogens and 3D coordinates,
    which is what a crystal-structure or MOL2 export actually carries."""
    from rdkit.Chem import AllChem

    writer = Chem.SDWriter(str(path))
    try:
        for smiles in smiles_list:
            mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
            AllChem.EmbedMolecule(mol, randomSeed=0xC0FFEE)
            writer.write(mol)
    finally:
        writer.close()


class TestSdfMatchesSmiles:
    SMILES = [
        "CCO",
        "c1ccccc1",
        "CC(=O)Nc1ccc(O)cc1",
        "c1ccc2[nH]ccc2c1",
        "CCn1c(=S)[nH]c(=O)c2ccccc21",
    ]

    @pytest.fixture
    def corpus(self, tmp_path):
        from parameters import load

        smi = tmp_path / "c.smi"
        smi.write_text("\n".join(self.SMILES) + "\n")
        sdf = tmp_path / "c.sdf"
        _write_sdf(sdf, self.SMILES)
        from_smiles = [m for m in load.molecules(smi) if m is not None]
        from_sdf = load.molecules(sdf)
        assert len(from_smiles) == len(from_sdf) == len(self.SMILES)
        return from_smiles, from_sdf

    def test_hydrogen_counts_match_the_smiles_reader(self, corpus):
        """Bug 1. Without `UpdatePropertyCache` every count here is zero."""
        from_smiles, from_sdf = corpus
        for smiles, a, b in zip(self.SMILES, from_smiles, from_sdf):
            assert [at.GetTotalNumHs() for at in a.GetAtoms()] == [
                at.GetTotalNumHs() for at in b.GetAtoms()
            ], f"hydrogen counts differ between the two readers for {smiles}"

    def test_no_explicit_hydrogens_survive(self, corpus):
        _, from_sdf = corpus
        for mol in from_sdf:
            assert not any(a.GetSymbol() == "H" for a in mol.GetAtoms())

    def test_graph_roundtrip_matches_the_smiles_reader(self, constants, corpus):
        """
        The headline assertion: the same molecule read either way must come back
        out of the graph as the same molecule. Representation may differ -- one
        side may carry a Kekule form and the other aromatic flags -- so this
        compares canonical SMILES and not the tensors.
        """
        from MolecularGraph import PreprocessingGraph

        from_smiles, from_sdf = corpus

        def through_graph(mol):
            smiles = PreprocessingGraph(
                constants=constants, molecule=mol
            ).get_smiles()
            assert smiles is not None
            parsed = Chem.MolFromSmiles(smiles)
            assert parsed is not None, f"graph_to_mol produced unparseable {smiles}"
            return Chem.MolToSmiles(parsed, canonical=True)

        for smiles, a, b in zip(self.SMILES, from_smiles, from_sdf):
            assert through_graph(a) == through_graph(b), (
                f"{smiles} round-trips differently depending on whether it was "
                "read as SMILES or as a connection table"
            )

    def test_written_sdf_reads_back_kekulizably(self, tmp_path):
        """
        Bug 2. Every writer in this repository re-emits what the reader handed
        it, so a reader that replaces bond orders with aromatic flags makes the
        round trip lossy. Preprocessing kekulizes under the default four-feature
        vocabulary, so a split file that cannot be kekulized kills the job
        partway through -- after the splits have been written.
        """
        from parameters import load

        source = tmp_path / "c.sdf"
        _write_sdf(source, self.SMILES)

        rewritten = tmp_path / "again.sdf"
        writer = Chem.SDWriter(str(rewritten))
        writer.SetKekulize(False)  # as `split_sdf_file` writes it
        try:
            for mol in load.molecules(source):
                writer.write(mol)
        finally:
            writer.close()

        for mol in load.molecules(rewritten):
            editable = Chem.RWMol(mol)
            Chem.Kekulize(editable, clearAromaticFlags=True)


class TestSmilesHeaderDetection:
    """
    A fifth case, on the same justification: `load.molecules` decided whether a
    SMILES file has a header by looking for the exact string "SMILES", and
    `scripts/cage-create-dataset.py` writes its header as lowercase `smiles`.
    The header line was therefore handed to the parser as a molecule, came back
    None, and was counted among the corpus's unparseable rows -- a silently
    wrong molecule count in the one place this project reports corpus sizes
    from. No SMILES string can contain the letters of "smiles" in order, since
    m, i, l and e are not atom symbols, so the case-insensitive test cannot
    mistake a molecule for a header.
    """

    MOLECULES = ["CCO", "c1ccccc1", "CCN"]

    @pytest.mark.parametrize("header", ["SMILES\tname", "smiles\tname", "Smiles\tname"])
    def test_a_header_of_any_case_is_not_read_as_a_molecule(self, tmp_path, header):
        from parameters import load

        path = tmp_path / "corpus.smi"
        path.write_text(header + "\n" + "\n".join(self.MOLECULES) + "\n")

        # A for-loop rather than `list(...)`: RDKit's SmilesMolSupplier
        # implements both `__len__` and the iterator protocol, and `list()`
        # returns EMPTY on a fresh one while iteration returns every molecule.
        molecules = [mol for mol in load.molecules(path)]
        assert len(molecules) == len(self.MOLECULES)
        assert all(mol is not None for mol in molecules)
        assert [Chem.MolToSmiles(mol) for mol in molecules] == [
            Chem.MolToSmiles(Chem.MolFromSmiles(s)) for s in self.MOLECULES
        ]

    def test_a_headerless_file_keeps_its_first_molecule(self, tmp_path):
        from parameters import load

        path = tmp_path / "corpus.smi"
        path.write_text("\n".join(self.MOLECULES) + "\n")

        molecules = [m for m in load.molecules(path) if m is not None]
        assert len(molecules) == len(self.MOLECULES)


class TestLargePolycyclicSmilesParsing:
    """
    Bridged polycyclic organic cages (>150 heavy atoms) trigger exponential
    time/memory blow-up inside RDKit's `SANITIZE_SYMMRINGS` (`SymmetrizeSSSR`),
    which OOM-killed all seven CPU preprocess jobs on Arrhenius when scanning
    `cage_organic.smi` in `extra_dataset`. Verify both `fast_scan` and full
    parsing stay fast on a real 208-atom bridged cage while <=150-atom
    molecules keep standard RDKit `_CIPCode` stereochemistry assignment.
    """

    CAGE_SMILES = (
        "C1=Nc2ccc(cc2)-c2ccc(cc2)-c2ccc(cc2)-c2ccc(cc2)N=CCCCN2CCCC="
        "Nc3ccc(cc3)-c3ccc(cc3)-c3ccc(cc3)-c3ccc(cc3)N=CCCCN3CCCC="
        "Nc4ccc(cc4)-c4ccc(cc4)-c4ccc(cc4)-c4ccc(cc4)N=CCCCN(CCC1)CCCC="
        "Nc1ccc(cc1)-c1ccc(cc1)-c1ccc(cc1)-c1ccc(cc1)N=CCCCN(CCCC="
        "Nc1ccc(cc1)-c1ccc(cc1)-c1ccc(cc1)-c1ccc(cc1)N=CCCC2)CCCC="
        "Nc1ccc(cc1)-c1ccc(cc1)-c1ccc(cc1)-c1ccc(cc1)N=CCCC3"
    )

    def test_bridged_cage_parses_without_symmring_blowup(self):
        import time
        from parameters import load

        t0 = time.perf_counter()
        fast = load.mol_from_smiles(self.CAGE_SMILES, fast_scan=True)
        full = load.mol_from_smiles(self.CAGE_SMILES, fast_scan=False)
        elapsed = time.perf_counter() - t0

        assert fast is not None and full is not None
        assert elapsed < 2.0, f"Bridged cage parsing regressed to {elapsed:.2f}s"
        assert fast.GetNumAtoms() == full.GetNumAtoms() > 150
        assert {a.GetSymbol() for a in fast.GetAtoms()} == {
            a.GetSymbol() for a in full.GetAtoms()
        }
        assert {a.GetFormalCharge() for a in fast.GetAtoms()} == {
            a.GetFormalCharge() for a in full.GetAtoms()
        }

    def test_small_chiral_molecule_preserves_cip_code(self):
        from parameters import load

        mol = load.mol_from_smiles("C[C@H](N)C(=O)O", fast_scan=False)
        assert mol is not None
        cip_codes = [
            a.GetProp("_CIPCode") for a in mol.GetAtoms() if a.HasProp("_CIPCode")
        ]
        assert cip_codes == ["S"]

