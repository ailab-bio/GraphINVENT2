"""
Defines molecular graph representations used at each stage of the pipeline.

  MolecularGraph      -- abstract base class shared by all three representations
  PreprocessingGraph  -- numpy-based graph used when building the HDF5 datasets
  TrainingGraph       -- tensor-based graph used as model input during training
  GenerationGraph     -- tensor-based graph built incrementally during generation
"""

# load general packages and functions
import itertools
import random
from collections import namedtuple
from copy import copy as shallow_copy
from typing import Iterator, Tuple, Union

import numpy as np
import rdkit
import torch

# load GraphINVENT-specific functions
import util
from rdkit.Chem.rdmolfiles import MolToSmiles


class MolecularGraph:
    """
    Abstract base class for all molecular graph representations.

    A molecular graph stores a molecule as:
      - a node feature matrix  (one row per atom, columns = atom type + formal
        charge + implicit H count + ...)
      - an edge feature tensor (shape [N, N, bond_types], symmetric, zero on
        the diagonal)

    Three concrete subclasses serve different parts of the pipeline:

    ``PreprocessingGraph``
        Built from an ``rdkit.Chem.Mol`` during the preprocessing job.  Stores
        node/edge features as ``np.ndarray``s so they can be written to HDF5.
        Generates the *decoding route* — the ordered sequence of subgraphs and
        target action probabilities that the model will learn from.

    ``TrainingGraph``
        Reconstructed from HDF5 data during training.  Uses ``torch.Tensor``s
        so batches can be moved to GPU.  Read-only; no graph-building methods.

    ``GenerationGraph``
        Built incrementally during molecule generation by applying successive
        actions sampled from the model's predicted action probabilities.  Uses ``torch.Tensor``s.
    """

    def __init__(
        self,
        constants: namedtuple,
        molecule: rdkit.Chem.Mol,
        node_features: Union[np.ndarray, torch.Tensor],
        edge_features: Union[np.ndarray, torch.Tensor],
        atom_feature_vector: torch.Tensor,
    ) -> None:
        """
        Args:
        ----
            constants (namedtuple)             : Contains job parameters as
                                                 well as global constants.
            molecule (rdkit.Chem.Mol)          : Input used for creating
                                                 `PreprocessingGraph`.
            atom_feature_vector (torch.Tensor) : Input used for creating
                                                 `TrainingGraph`.
        """
        self.constants = constants

        # node_idx -> desired CIP code, populated by `features_to_atom` and
        # consumed by `_apply_chirality` once the molecule is complete
        self._desired_cip: dict = {}

        # placeholders (these are set in the respective sub-classes)
        self.molecule = None
        self.node_features = None
        self.edge_features = None
        self.n_nodes = None

    def get_graph_state(self) -> None:
        """
        This function is implemented in each subclass, since preprocessing
        graphs use `np.ndarray`s and training/generation graphs use
        `torch.Tensor`s.
        """
        raise NotImplementedError

    def get_n_edges(self) -> int:
        """
        Gets the number of edges in the `MolecularGraph`.
        """
        # divide by 2 to avoid double-counting edges
        n_edges = self.edge_features.sum() // 2
        return n_edges

    def get_molecule(self) -> rdkit.Chem.Mol:
        """
        Gets the molecule representation of the current `MolecularGraph`.
        """
        # No `if self.molecule is False` guard: `__init__` sets
        # `self.molecule = None` whatever the subclass passed, so that branch
        # was never taken, and `GenerationGraph` overrides this method anyway.
        self.molecule = self.graph_to_mol()
        return self.molecule

    def get_smiles(self) -> str:
        """
        Gets the SMILES representation of the current `MolecularGraph`.
        """
        mol = self.get_molecule()
        if mol is None:
            return None
        try:
            smiles = MolToSmiles(mol, kekuleSmiles=False)
        except (ValueError, RuntimeError):
            smiles = None
        return smiles

    def _orient_dative(
        self, molecule: rdkit.Chem.RWMol, begin: int, end: int
    ) -> Tuple[int, int]:
        """
        Points a dative bond from the donor at the metal, raising when it cannot.

        The rule itself is `util.orient_dative_bond`, shared with both
        generators. This is the preprocessing policy for an undecidable bond:
        raise, because a curated corpus that contains one is a corpus error and
        the structure should be fixed rather than dropped.
        """
        oriented = util.orient_dative_bond(
            molecule, begin, end, self.constants.dative_acceptors
        )
        if oriented is None:
            both = (
                "both"
                if molecule.GetAtomWithIdx(begin).GetSymbol()
                in self.constants.dative_acceptors
                else "neither"
            )
            raise ValueError(
                "MolecularGraphError: a dative bond joins "
                f"{molecule.GetAtomWithIdx(begin).GetSymbol()} and "
                f"{molecule.GetAtomWithIdx(end).GetSymbol()}, of which "
                f"{both} is a dative acceptor, so the bond's direction cannot "
                "be recovered from the symmetric edge tensor.\n"
                "Add the metal to `DATIVE_ACCEPTORS` in parameters/config.py, "
                "or do not model this bond as dative."
            )
        return oriented

    def graph_to_mol(self) -> rdkit.Chem.Mol:
        """
        Generates the `rdkit.Chem.Mol` object corresponding to the graph.

        The function uses for a given graph:
          * `n_nodes`       : number of nodes in graph
          * `node_features` : node feature matrix, a |V|x|NF| matrix
          * `edge_features` : edge feature tensor, a |V|x|V|x|B| tensor

        Above, V is the set of all nodes in a graph, NF is the set of node
        features, and B is the set of available bond types.
        """
        # create empty editable `rdkit.Chem.Mol` object
        molecule = rdkit.Chem.RWMol()

        # add atoms to `rdkit.Chem.Mol` and keep track of idx
        node_to_idx = {}

        for v in range(0, self.n_nodes):
            atom_to_add = self.features_to_atom(node_idx=v)
            molecule_idx = molecule.AddAtom(atom_to_add)
            node_to_idx[v] = molecule_idx

        # add bonds between adjacent atoms
        for bond_type in range(self.constants.n_edge_features):
            # `self.edge_features[:, :, bond_type]` is an adjacency matrix
            #  for that specific `bond_type`
            for bond_idx1, row in enumerate(
                self.edge_features[: self.n_nodes, : self.n_nodes, bond_type]
            ):
                # traverse only half adjacency matrix to not duplicate bonds
                for bond_idx2 in range(bond_idx1):
                    bond = row[bond_idx2]
                    if bond:  # if `bond_idx1` and `bond_idx2` are bonded
                        begin, end = node_to_idx[bond_idx1], node_to_idx[bond_idx2]
                        rdkit_bond_type = self.constants.int_to_bondtype[bond_type]
                        if rdkit_bond_type == rdkit.Chem.BondType.DATIVE:
                            begin, end = self._orient_dative(molecule, begin, end)
                        try:  # try adding the bond to `rdkit.Chem.Mol` object
                            molecule.AddBond(begin, end, rdkit_bond_type)
                        except (TypeError, RuntimeError, AttributeError):
                            # errors occur if the above `AddBond()` action tries
                            # to add multiple bonds to a node pair (should not
                            # happen, but kept here as a safety)
                            raise ValueError(
                                "MolecularGraphError: Multiple "
                                "edges connecting a single pair "
                                "of nodes in graph."
                            )

        try:  # convert from `rdkit.Chem.RWMol` to Mol object
            molecule = molecule.GetMol()
        except AttributeError:  # raised if molecules is `None`
            pass

        # if `ignore_H` flag is used, "sanitize" the structure to correct
        # the number of implicit hydrogens (otherwise, they will all stay at 0)
        if self.constants.ignore_H and molecule:
            try:
                rdkit.Chem.SanitizeMol(molecule)
            except ValueError:
                # raised if `molecule` is False, None, or too ugly to sanitize
                pass

        if self.constants.use_chirality and molecule and self._desired_cip:
            self._apply_chirality(molecule)

        return molecule

    def _apply_chirality(self, molecule: rdkit.Chem.Mol) -> None:
        """
        Restores R/S stereochemistry recorded by `features_to_atom`.

        A CIP code is a property *of the whole molecule*, not of an atom in
        isolation -- it depends on the neighbor ordering -- so it cannot be
        written directly onto an atom.  Instead each stereocenter is given a
        tetrahedral tag, RDKit is asked to recompute the CIP codes, and any
        center that came out with the wrong handedness is flipped.
        """
        from rdkit.Chem import ChiralType

        centers = {
            idx: code
            for idx, code in self._desired_cip.items()
            if code in ("R", "S") and idx < molecule.GetNumAtoms()
        }
        if not centers:
            return

        try:
            rdkit.Chem.SanitizeMol(molecule)
        except (ValueError, RuntimeError):
            return  # too malformed for stereochemistry to be meaningful

        for idx in centers:
            molecule.GetAtomWithIdx(idx).SetChiralTag(ChiralType.CHI_TETRAHEDRAL_CW)
        rdkit.Chem.AssignStereochemistry(molecule, cleanIt=True, force=True)

        flipped = False
        for idx, code in centers.items():
            atom = molecule.GetAtomWithIdx(idx)
            if atom.GetPropsAsDict().get("_CIPCode") != code:
                atom.SetChiralTag(ChiralType.CHI_TETRAHEDRAL_CCW)
                flipped = True
        if flipped:
            rdkit.Chem.AssignStereochemistry(molecule, cleanIt=True, force=True)

    def features_to_atom(self, node_idx: int) -> rdkit.Chem.Atom:
        """
        Converts the atomic feature vector corresponding to the atom indicated
        by input `node_idx` into an `rdkit.Atom` object.

        The atomic feature vector describes a unique node on a graph using
        concatenated one-hot encoded vectors for the features of interest (e.g.
        atom type, formal charge), and is a row of `self.node_features`. Note
        that if `ignore_H` flag is used, will assign a placeholder of 0 to the
        number of implicit hydrogens in the atom (to be corrected for later via
        kekulization).

        Args:
        ----
            node_idx (int) : Index for a node feature vector (i.e. a row of
                             `self.node_features`).

        Returns:
        -------
            new_atom (rdkit.Atom) : Atom object.
        """
        # determine the nonzero indices of the feature vector
        feature_vector = self.node_features[node_idx]
        try:  # if `feature_vector` is a `torch.Tensor`
            nonzero_idc = torch.nonzero(feature_vector)
        except TypeError:  # if `feature_vector` is a `numpy.ndarray`
            nonzero_idc = np.nonzero(feature_vector)[0]

        # determine atom symbol
        atom_idx = nonzero_idc[0]
        atom_type = self.constants.atom_types[atom_idx]
        new_atom = rdkit.Chem.Atom(atom_type)

        # determine formal charge
        fc_idx = nonzero_idc[1] - self.constants.n_atom_types
        formal_charge = self.constants.formal_charge[fc_idx]

        new_atom.SetFormalCharge(formal_charge)

        # determine number of implicit Hs
        if not self.constants.use_explicit_H and not self.constants.ignore_H:
            total_num_h_idx = (
                nonzero_idc[2]
                - self.constants.n_atom_types
                - self.constants.n_formal_charge
            )
            total_num_h = self.constants.imp_H[total_num_h_idx]

            # `SetUnsignedProp("_TotalNumHs", ...)` writes a property RDKit never
            # reads, so the H count was silently discarded.  Every aromatic N-H
            # heterocycle (pyrrole, indole, imidazole, pyrazole, tetrazole) then
            # failed to kekulize and was counted invalid.
            new_atom.SetNumExplicitHs(int(total_num_h))
            new_atom.SetNoImplicit(True)

        elif self.constants.ignore_H:
            # Hs will be set with structure is sanitized later
            pass

        # determine chirality
        if self.constants.use_chirality:
            cip_code_idx = (
                nonzero_idc[-1]
                - self.constants.n_atom_types
                - self.constants.n_formal_charge
                - bool(
                    not self.constants.use_explicit_H and not self.constants.ignore_H
                )
                * self.constants.n_imp_H
            )
            cip_code = self.constants.chirality[cip_code_idx]
            # Only remember it here.  Setting `_CIPCode` directly has no effect:
            # RDKit recomputes CIP codes from the chiral tags during
            # sanitisation and wipes the property, so R and S both decoded to
            # the same achiral molecule.  `_apply_chirality` sets real tags once
            # the whole molecule (and hence the neighbor order) exists.
            self._desired_cip[node_idx] = cip_code

        return new_atom

    def mol_to_graph(self, molecule: rdkit.Chem.Mol) -> None:
        """
        Generates the graph representation (`self.node_features` and
        `self.edge_features`) when creating a new `PreprocessingGraph`.
        """
        n_atoms = self.n_nodes
        atoms = map(molecule.GetAtomWithIdx, range(n_atoms))

        # build the node features matrix using a Numpy array
        node_features = np.array(list(map(self.atom_features, atoms)), dtype=np.int32)

        # build the edge features tensor using a Numpy array
        edge_features = np.zeros(
            [n_atoms, n_atoms, self.constants.n_edge_features], dtype=np.int32
        )
        for bond in molecule.GetBonds():
            i = bond.GetBeginAtomIdx()
            j = bond.GetEndAtomIdx()
            try:
                bond_type = self.constants.bondtype_to_int[bond.GetBondType()]
            except KeyError:
                # A bare KeyError here reads as `KeyError:
                # rdkit.Chem.rdchem.BondType.DATIVE` and names neither the
                # config key that turns the type on nor the types that are
                # implemented, which is exactly what preprocessing a cage
                # corpus without `use_dative_bonds` produced.
                name = str(bond.GetBondType()).rsplit(".", 1)[-1]
                implemented = ", ".join(
                    str(key).rsplit(".", 1)[-1]
                    for key in self.constants.bondtype_to_int
                )
                hint = {
                    "DATIVE": "Set use_dative_bonds: true to model metal-ligand "
                    "coordination as an edge feature. It is true by default, so "
                    "this dataset turned it off.",
                    "AROMATIC": "Preprocessing kekulizes when use_aromatic_bonds "
                    "is false, which is the default, so an AROMATIC bond "
                    "reaching here means kekulization was skipped rather than "
                    "that the channel is missing.",
                }.get(
                    name,
                    "This bond type has no edge feature and none of the config "
                    "keys adds one.",
                )
                raise ValueError(
                    f"A molecule carries a {name} bond, which this dataset's "
                    f"edge features cannot encode.\n"
                    f"Implemented bond types: {implemented}.\n"
                    f"{hint}"
                ) from None
            edge_features[i, j, bond_type] = 1
            edge_features[j, i, bond_type] = 1

        # define the number of nodes
        self.n_nodes = n_atoms

        self.node_features = node_features  # not padded!
        self.edge_features = edge_features  # not padded!


class PreprocessingGraph(MolecularGraph):
    """
    Class for molecular graphs to be used during the data preprocessing phase.
    Uses `np.ndarray`s for the graph attributes, so they can be stored as HDF5
    datasets. These are never loaded onto the GPU.
    """

    def __init__(self, constants: namedtuple, molecule: rdkit.Chem.Mol) -> None:
        super().__init__(
            constants,
            molecule=False,
            node_features=False,
            edge_features=False,
            atom_feature_vector=False,
        )

        # define values previously set to `None` or undefined
        self.node_ordering = None  # to be defined in `self.node_remap()`

        if self.constants.use_explicit_H and not self.constants.ignore_H:
            molecule = rdkit.Chem.AddHs(molecule)

        if not self.constants.use_aromatic_bonds:
            molecule = self._kekulize(molecule)

        self.n_nodes = molecule.GetNumAtoms()

        # get the graph attributes from the `rdkit.Chem.Mol()` object
        self.mol_to_graph(molecule=molecule)

        # remap the nodes using either a canonical or random node ordering
        self.node_remap(molecule=molecule)

        # pad up to size of largest graph in dataset (`self.constants.max_n_nodes`)
        self.pad_graph_representation()

    @staticmethod
    def _kekulize(molecule: rdkit.Chem.Mol) -> rdkit.Chem.Mol:
        """
        Rewrites aromatic rings into their Kekule form, raising by name.

        Here rather than in `DataProcessor.get_graph`, which is where it lived
        until 2026-12-15, because that is only one of the routes into this
        class: anything building a `PreprocessingGraph` from a corpus directly
        skipped the step and then hit `mol_to_graph`'s KeyError on an AROMATIC
        bond several frames away, reported as a missing edge feature rather
        than as a skipped kekulization. The edge vocabulary has no aromatic
        channel by default, so kekulizing is part of building the graph.

        A copy is kekulized rather than the caller's molecule, which is shared
        with the condition-vector and corpus bookkeeping that still wants the
        aromatic perception.
        """
        kekulized = rdkit.Chem.RWMol(molecule)
        try:
            rdkit.Chem.Kekulize(kekulized, clearAromaticFlags=True)
        except rdkit.Chem.rdchem.KekulizeException as error:
            raise ValueError(
                f"RDKit cannot kekulize {rdkit.Chem.MolToSmiles(molecule)!r}: "
                f"{error}\n"
                "Preprocessing kekulizes because use_aromatic_bonds is false, "
                "which is the default: the edge vocabulary is SINGLE, DOUBLE, "
                "TRIPLE, DATIVE and has no aromatic channel to store this bond "
                "in.\n"
                "Either drop this molecule from the corpus -- which is right "
                "when it is a valence-broken extraction artifact -- or set "
                "use_aromatic_bonds: true for this dataset, which widens "
                "n_edge_features to 5 and makes its checkpoints incompatible "
                "with every other dataset's."
            ) from None
        return kekulized.GetMol()

    def atom_features(self, atom: rdkit.Chem.Atom) -> np.ndarray:
        """
        Generates the feature vector for a given node on a molecular graph. Uses
        the following descriptors to recreate the molecular graph: atom type,
        formal charge, and, if specified, number of implicit Hs and chirality.
        The first two descriptors are the bare minimum needed.

        Args:
        ----
            atom (rdkit.Chem.Atom) : Atom in molecule for which to get feature
                                     vector.

        Returns:
        -------
            feature_vector (numpy.ndarray) : Corresponding feature vector.
        """
        feature_vector_generator = itertools.chain(
            util.one_hot_encode(atom.GetSymbol(), self.constants.atom_types),
            util.one_hot_encode(atom.GetFormalCharge(), self.constants.formal_charge),
        )
        if not self.constants.use_explicit_H and not self.constants.ignore_H:
            feature_vector_generator = itertools.chain(
                feature_vector_generator,
                util.one_hot_encode(atom.GetTotalNumHs(), self.constants.imp_H),
            )
        if self.constants.use_chirality:
            try:
                chiral_state = atom.GetProp("_CIPCode")
            except KeyError:
                chiral_state = self.constants.chirality[0]  # "None"

            feature_vector_generator = itertools.chain(
                feature_vector_generator,
                util.one_hot_encode(chiral_state, self.constants.chirality),
            )

        feature_vector = np.fromiter(feature_vector_generator, int)

        return feature_vector

    def breadth_first_search(self, node_ranking: list, node_init: int = 0) -> list:
        """
        Starting from the specified `node_init` in the graph, uses a breadth-
        first search (BFS) algorithm to find all adjacent nodes, returning an
        ordered list of these nodes. Prioritizes the nodes based on the input
        `node_ranking`. The function uses the edge feature tensor to find
        adjacent nodes.

        Args:
        ----
            node_ranking (list) : Contains the ranking of all the nodes in the
                                  graph (e.g. the canonical RDKit node ranking,
                                  or a random ranking).
            node_init (int)     : Index of node to start the BFS from. Default 0.

        Returns:
        -------
            nodes_visited (list) : BFS ordering for nodes in the molecular graph.
        """
        nodes_visited = [node_init]
        last_nodes_visited = [node_init]

        # loop until all nodes have been visited
        while len(nodes_visited) < self.n_nodes:
            if not last_nodes_visited:
                # No frontier left but nodes remain: the graph is disconnected
                # (e.g. a salt or a mixture).  Without this the loop spins
                # forever and wedges the whole preprocessing job silently.
                raise ValueError(
                    "MolecularGraphError: molecular graph is disconnected "
                    f"({len(nodes_visited)} of {self.n_nodes} atoms reachable). "
                    "Multi-fragment inputs (salts, mixtures) are not supported "
                    "-- strip counter-ions or keep the largest fragment."
                )
            neighboring_nodes = []

            for node in last_nodes_visited:
                neighbor_nodes = []
                for bond_type in range(self.constants.n_edge_features):
                    neighbor_nodes.extend(
                        list(np.nonzero(self.edge_features[node, :, bond_type])[0])
                    )
                new_neighbor_nodes = list(
                    set(neighbor_nodes) - (set(neighbor_nodes) & set(nodes_visited))
                )
                node_importance = [
                    node_ranking[neighbor_node] for neighbor_node in new_neighbor_nodes
                ]

                # check all neighboring nodes and sort in order of importance
                while sum(node_importance) != -len(node_importance):
                    next_node = node_importance.index(max(node_importance))
                    neighboring_nodes.append(new_neighbor_nodes[next_node])
                    node_importance[next_node] = -1

            # `dict.fromkeys` de-duplicates while PRESERVING the ranking order
            # established above; `set(...)` discarded it and left the nodes in
            # ascending-index order, so `use_canon` was not canonical at all.
            neighboring_nodes = list(dict.fromkeys(neighboring_nodes))

            # append the new, sorted neighboring nodes to list of visited nodes
            nodes_visited.extend(neighboring_nodes)

            # update the list of most recently visited nodes
            last_nodes_visited = neighboring_nodes

        return nodes_visited

    def depth_first_search(self, node_ranking: list, node_init: int = 0) -> list:
        """
        Starting from the specified `node_init` in the graph, uses a depth-first
        search (DFS) algorithm to find the longest branch nodes, returning an
        ordered list of the nodes traversed. Prioritizes the nodes based on the
        input `node_ranking`. The function uses the edge feature tensor to find
        adjacent nodes.

        Args:
        ----
            node_ranking (list) : Contains the ranking of all the nodes in the
                                  graph (e.g. the canonical RDKit node ranking,
                                  or a random ranking).
            node_init (int)     : Index of node to start the DFS from. Default 0.

        Returns:
        -------
            nodes_visited (list) : DFS ordering for nodes in the molecular graph.
        """
        nodes_visited = [node_init]
        last_node_visited = node_init

        # loop until all nodes have been visited
        while len(nodes_visited) < self.n_nodes:
            neighbor_nodes = []
            for bond_type in range(self.constants.n_edge_features):
                neighbor_nodes.extend(
                    list(
                        np.nonzero(self.edge_features[last_node_visited, :, bond_type])[
                            0
                        ]
                    )
                )
            new_neighbor_nodes = list(
                set(neighbor_nodes) - (set(neighbor_nodes) & set(nodes_visited))
            )

            if not new_neighbor_nodes:  # list is empty
                # backtrack if there are no "new" neighbor nodes i.e. reached end of branch
                current_node_idx = nodes_visited.index(last_node_visited)
                last_node_visited = nodes_visited[current_node_idx - 1]
                continue

            node_importance = [
                node_ranking[neighbor_node] for neighbor_node in new_neighbor_nodes
            ]

            # get the most important of the neighboring nodes
            most_important_neighbor_node = node_importance.index(max(node_importance))

            # append the new, sorted neighboring nodes to list of visited nodes
            nodes_visited.extend([new_neighbor_nodes[most_important_neighbor_node]])

            # update the most recently visited node
            last_node_visited = new_neighbor_nodes[most_important_neighbor_node]

        return nodes_visited

    def node_remap(self, molecule: rdkit.Chem.Mol) -> None:
        """
        Remaps nodes in `rdkit.Chem.Mol` object (`molecule`) either randomly, or
        using RDKit's canonical node ordering. This depends on if `use_canon` is
        specified or not.
        """
        if not self.constants.use_canon:
            # get a *random* node ranking
            atom_ranking = list(range(self.n_nodes))
            random.shuffle(atom_ranking)
        else:
            # get RDKit canonical ranking
            atom_ranking = list(rdkit.Chem.CanonicalRankAtoms(molecule, breakTies=True))

        # Start from the highest-ranked node.  `atom_ranking[0]` is the *rank of
        # atom 0*, not a node index -- using it as an index made the traversal
        # depend on the order the atoms happened to be written in the SMILES,
        # so equivalent SMILES for the same molecule gave different graphs.
        node_init = int(np.argmax(atom_ranking))

        if self.constants.decoding_route == "bfs":
            self.node_ordering = self.breadth_first_search(
                node_ranking=atom_ranking, node_init=node_init
            )
        elif self.constants.decoding_route == "dfs":
            self.node_ordering = self.depth_first_search(
                node_ranking=atom_ranking, node_init=node_init
            )
        else:
            raise ValueError(
                f"Unknown decoding_route '{self.constants.decoding_route}'; "
                "expected 'bfs' or 'dfs'."
            )

        # reorder all nodes according to new node ranking
        self.reorder_nodes()

    def get_action_probs(self) -> np.ndarray:
        """
        For a given subgraph along a decoding route for a `PreprocessingGraph`,
        computes the target decoding action probabilities that would take you to the next
        subgraph (adding one edge/node). Used when generating the training data.

        Returns:
        -------
            The graph decoding action probabilities, comprised of the following probability values:

            f_add (numpy.ndarray)  : Add action probabilities. Size Mx|A|x|F|x|H|x|B| tensor whose
                                     elements are the probabilities of adding a new
                                     atom of type a with formal charge f and implicit
                                     Hs h to existing atom v with a new bond of type
                                     b. If `use_chirality`==True, it is instead a
                                     size Mx|A|x|F|x|H|x|C|x|B| tensor, whose elements
                                     are the probabilities of adding such an atom
                                     with chiral state c.
            f_conn (numpy.ndarray) : Connect action probabilities. Size |V|x|B| matrix, whose
                                     elements are the probability of connecting
                                     the last appended atom with existing atom v
                                     using a new bond of type b.
            f_term (int)           : Terminate action probabilities. Scalar indicating probability
                                     of terminating the graph.

            M is the maximum number of nodes in a graph in any set (train, test,
            val), A is the set of atom types, F is the set of formal charges,
            H is the set of implicit Hs, C is the set of chiral states, and B
            is the set of bond types.
        """
        # determine the indices of the atom descriptors (e.g. atom type)
        last_node_idx = self.n_nodes - 1  # zero-indexing
        fv_nonzero_idc = self.get_nonzero_feature_indices(node_idx=last_node_idx)

        # initialize action probability distribution (action probabilities)
        f_add = np.zeros(self.constants.dim_f_add, dtype=np.int32)
        f_conn = np.zeros(self.constants.dim_f_conn, dtype=np.int32)

        # determine which nodes are bonded
        bonded_nodes = []
        for bond_type in range(self.constants.n_edge_features):
            bonded_nodes.extend(
                list(np.nonzero(self.edge_features[:, last_node_idx, bond_type])[0])
            )

        if bonded_nodes:
            degree = len(bonded_nodes)
            v_idx = bonded_nodes[-1]  # idx of node to form bond with
            bond_type_forming = int(
                np.nonzero(self.edge_features[v_idx, last_node_idx, :])[0][0]
            )

            if degree > 1:
                # if multiple bonds to one node first add bonds one by one
                # (modify `f_conn`)
                f_conn[v_idx, bond_type_forming] = 1
            else:
                # if only bound to one node, bond and node addition is one move
                # (modify `f_add`)
                f_add[tuple([v_idx] + fv_nonzero_idc + [bond_type_forming])] = 1
        else:
            # if it is the last node in the graph, node addition occurs in one
            # move (modify `f_add`); uses a dummy edge to "connect" to node 0
            f_add[tuple([0] + fv_nonzero_idc + [0])] = 1

        # concatenate `f_add`, `f_conn`, and `f_term` (`f_term`==0)
        action_probs = np.concatenate(
            (f_add.ravel(), f_conn.ravel(), np.array([0], dtype=np.int32))
        )
        return action_probs

    def get_final_action_probs(self) -> np.ndarray:
        """
        For a given subgraph along a decoding route for a `PreprocessingGraph`,
        computes the target decoding action probabilities that would indicate termination. Used
        when generating the training data.

        Returns:
        -------
            The graph decoding action probabilities, comprised of the following probability
            values (see `get_action_probs()` docstring above):

            f_add (numpy.ndarray)  : Add action probabilities.
            f_conn (numpy.ndarray) : Connect action probabilities.
            f_term (int)           : Terminate action probabilities. Scalar (1, since terminating)
                                     indicating the probability of terminating
                                     the graph generation.
        """
        # initialize action probability distribution (action probabilities)
        f_add = np.zeros(self.constants.dim_f_add, dtype=np.int32)
        f_conn = np.zeros(self.constants.dim_f_conn, dtype=np.int32)

        # concatenate `f_add`, `f_conn`, and `f_term` (`f_term`==0)
        action_probs = np.concatenate(
            (f_add.ravel(), f_conn.ravel(), np.array([1], dtype=np.int32))
        )
        return action_probs

    def get_graph_state(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Returns the graph representation of the current `PreprocessingGraph`.
        """
        return self.node_features, self.edge_features

    def get_nonzero_feature_indices(self, node_idx: int) -> list:
        """
        Gets indices of the nonzero values in a one-hot encoded atomic feature
        vector (for converting a feature vector into an `rdkit.Chem.Atom`
        object).

        Args:
        ----
            node_idx (int) : Index for a specific node in the `PreprocessingGraph`.

        Returns:
        -------
            segment_idc (list) : Contains the nonzero indices of the atom type,
                                 formal charge, number of implicit Hs, and chirality
                                 that describe a specific node in a feature vector.
                                 The indices are "corrected" for each one-hot encoded
                                 segment.
        """
        fv_idc = util.get_feature_vector_indices(self.constants)
        idc = np.nonzero(self.node_features[node_idx])[0]

        # correct for the concatenation of the different segments of each node
        # feature vector
        segment_idc = [idc[0]]
        for idx, value in enumerate(idc[1:]):
            segment_idc.append(value - fv_idc[idx])

        return segment_idc

    def reorder_nodes(self) -> None:
        """
        Remaps the numerical ordering of nodes in the graph as specified by the
        `self.node_ordering`. Modifies the `PreprocessingGraph` in place.
        """
        # first remap the node features matrix
        node_features_remapped = np.array(
            [self.node_features[node] for node in self.node_ordering], dtype=np.int32
        )

        # then remap the edge features tensor
        edge_features_rows_done = np.array(
            [self.edge_features[node, :, :] for node in self.node_ordering],
            dtype=np.int32,
        )
        edge_features_remapped = np.array(
            [edge_features_rows_done[:, node, :] for node in self.node_ordering],
            dtype=np.int32,
        )

        self.node_features = node_features_remapped
        self.edge_features = edge_features_remapped

    def pad_graph_representation(self) -> None:
        """
        Pads arrays to size corresponding to largest graph in training, testing,
        and validation datasets.
        """
        if self.n_nodes > self.constants.max_n_nodes:
            # Splitting drops oversized molecules, but a dataset whose three
            # .smi files were written elsewhere never went through that, and
            # the assignment below would fail on a broadcast error that says
            # nothing about why.
            raise ValueError(
                f"A molecule has {self.n_nodes} heavy atoms, but max_n_nodes is "
                f"{self.constants.max_n_nodes}, so it cannot be represented.\n"
                "Either raise max_n_nodes in the config and preprocess again, or "
                "remove the molecule from the split files. Run\n"
                "    python scripts/scan_features.py --corpus <your>.smi\n"
                "(or the .sdf) to see the 99th-percentile and the observed "
                "maximum atom count."
            )

        # int8, matching the HDF5 storage dtype: these are one-hot arrays, and
        # numpy's float64 default made every padded graph eight times larger
        # than the row it ends up as on disk.
        node_features_padded = np.zeros(
            (self.constants.max_n_nodes, self.constants.n_node_features),
            dtype=np.int8,
        )
        edge_features_padded = np.zeros(
            (
                self.constants.max_n_nodes,
                self.constants.max_n_nodes,
                self.constants.n_edge_features,
            ),
            dtype=np.int8,
        )

        # pad up to size of largest graph
        node_features_padded[: self.n_nodes, :] = self.node_features
        edge_features_padded[: self.n_nodes, : self.n_nodes, :] = self.edge_features

        self.node_features = node_features_padded
        self.edge_features = edge_features_padded

    def truncate_graph(self) -> None:
        """
        Truncates a molecule by editing its molecular graph (`self.node_features`
        and `self.edge_features`) in place. By default deletes the last node.

        If the last atom is bound to multiple atoms on the graph (i.e. a ring
        atom), then only deletes the least "important" bond, as determined from
        the breadth-first ordering. This is so as to allow the action probabilities to be broken
        up into multiple steps (add, connect, terminate).
        """
        last_atom_idx = self.n_nodes - 1

        if self.n_nodes == 1:
            # remove the last atom
            self.node_features[last_atom_idx, :] = 0
            self.n_nodes -= 1
        else:
            # determine how many bonds on the least important atom
            bond_idc = []
            for bond_type in range(self.constants.n_edge_features):
                bond_idc.extend(
                    list(np.nonzero(self.edge_features[:, last_atom_idx, bond_type])[0])
                )

            degree = len(bond_idc)

            if degree == 1:
                # delete atom from node features
                self.node_features[last_atom_idx, :] = 0
                self.n_nodes -= 1
            else:  # if degree > 1
                # if the last atom is bound to multiple atoms, only delete the
                # least important bond, but leave the atom and remaining bonds
                bond_idc = bond_idc[-1]  # mark bond for deletion (below)

            # delete bond from row feature tensor (first row, then column)
            self.edge_features[bond_idc, last_atom_idx, :] = 0
            self.edge_features[last_atom_idx, bond_idc, :] = 0

    def get_decoding_route_length(self) -> int:
        """
        Returns the number of subgraphs in the graph's decoding route, which is
        how many subgraphs would be formed in the process of deleting the last
        atom/bond in the molecule stepwise until only a single atom is left.
        This is the number of edges plus two: each action adds an edge, and the
        initial and final actions add one each.

        `DataProcessor.get_n_subgraphs` computes the same quantity straight off
        the `rdkit.Chem.Mol`, rather than building every `PreprocessingGraph` in
        the corpus twice to ask it, and the HDF5 datasets are allocated from
        that. Change what counts as a decoding action here and that has to
        change with it.

        Returns:
        -------
            n_decoding_graphs (int) : Number of subgraphs in the input graph's
                                      decoding route.
        """
        return int(self.get_n_edges() + 2)

    def _working_copy(self) -> "PreprocessingGraph":
        """
        A copy of this graph whose feature arrays can be truncated freely.

        A shallow copy with the two arrays replaced, rather than a `deepcopy`:
        `self.constants` is a namedtuple holding the atom-type and bond-type
        vocabularies, and deep-copying it rebuilt every one of those lists and
        dicts -- including the RDKit `BondType` keys of `bondtype_to_int` -- for
        a graph that only ever reads them. `_desired_cip` is given its own dict
        because `features_to_atom` writes into it.
        """
        copied = shallow_copy(self)
        copied.node_features = self.node_features.copy()
        copied.edge_features = self.edge_features.copy()
        copied._desired_cip = dict(self._desired_cip)
        return copied

    def get_decoding_route(self) -> Iterator[Tuple[list, np.ndarray]]:
        """
        Yields every state along this graph's decoding route, in order.

        State 0 is the finished molecule paired with the terminate action. State
        *i* is the molecule after *i* truncations, paired with the action
        probabilities that lead *out of* state *i - 1* -- the action distribution
        says how to get to the next graph, so it is read before the truncation
        that produces the state it is yielded with.

        One pass, where the caller used to ask for each state by index. Asking
        by index meant copying the full graph and re-truncating it from the top
        every time, so a route of length L cost L copies and L(L-1)/2
        truncations to produce L states. At the 108 heavy atoms of this
        project's largest program that is about 6,000 truncations per molecule
        and nobody noticed; a 300-atom coordination cage with 460 bonds has a
        route of 462 states and cost about 107,000, each scanning a 300-element
        column once per bond type, plus 462 deep copies of a padded
        360 KB adjacency tensor. This loop does L truncations and one copy.

        Yields:
        ------
            decoding_graph (list)     : Graph representation, structured as [X, E].
            action_probs (np.ndarray) : Flattened (f_add, f_conn, f_term).
        """
        molecular_graph = self._working_copy()

        # The arrays are truncated in place, so each state is handed out as a
        # copy; otherwise every yielded state would alias the same two arrays
        # and the caller would collect L references to the final, empty graph.
        action_probs = molecular_graph.get_final_action_probs()
        nodes, edges = molecular_graph.get_graph_state()
        yield [nodes.copy(), edges.copy()], action_probs

        for _ in range(1, self.get_decoding_route_length()):
            action_probs = molecular_graph.get_action_probs()
            molecular_graph.truncate_graph()
            nodes, edges = molecular_graph.get_graph_state()
            yield [nodes.copy(), edges.copy()], action_probs


class TrainingGraph(MolecularGraph):
    """
    Class for molecular graphs to be used during model training. Uses
    `torch.Tensor`s for the graph attributes, so they can be conveniently used
    on the GPU.
    """

    def __init__(
        self, constants: namedtuple, atom_feature_vector: torch.Tensor
    ) -> None:
        super().__init__(
            constants,
            molecule=False,
            node_features=False,
            edge_features=False,
            atom_feature_vector=False,
        )

        # define values previously set to `None` or undefined
        self.n_nodes = int(bool(1 in atom_feature_vector))

        # define graph attributes
        self.node_features = atom_feature_vector.unsqueeze(dim=0)

        self.edge_features = torch.Tensor(
            [[[0] * self.constants.n_edge_features]], device=self.constants.device
        )

        # initialize the padded graph representation arrays
        node_features_padded = torch.zeros(
            (self.constants.max_n_nodes, self.constants.n_node_features),
            device=self.constants.device,
        )
        edge_features_padded = torch.zeros(
            (
                self.constants.max_n_nodes,
                self.constants.max_n_nodes,
                self.constants.n_edge_features,
            ),
            device=self.constants.device,
        )

        # pad up to size of largest graph
        node_features_padded[: self.n_nodes, :] = self.node_features
        edge_features_padded[: self.n_nodes, : self.n_nodes, :] = self.edge_features

        self.node_features = node_features_padded
        self.edge_features = edge_features_padded

    def get_graph_state(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Returns the graph representation of the current `TrainingGraph`. Note
        that it will pad up all the graph attributes to those of the size of the
        largest graph.
        """
        # convert to torch.Tensors
        node_features_tensor = torch.Tensor(self.node_features)
        adjacency_tensor = torch.Tensor(self.edge_features)
        return node_features_tensor, adjacency_tensor


class GenerationGraph(MolecularGraph):
    """
    Class for molecular graphs to be used during graph generation. Uses
    `torch.Tensor`s for the graph attributes, so they can be conveniently used
    on the GPU.
    """

    def __init__(
        self,
        constants: namedtuple,
        molecule: rdkit.Chem.Mol,
        node_features: torch.Tensor,
        edge_features: torch.Tensor,
    ) -> None:
        super().__init__(
            constants,
            molecule=False,
            node_features=False,
            edge_features=False,
            atom_feature_vector=False,
        )

        try:
            self.n_nodes = molecule.GetNumAtoms()
        except AttributeError:
            self.n_nodes = 0

        self.molecule = molecule
        self.node_features = node_features
        self.edge_features = edge_features

    def get_molecule(self) -> rdkit.Chem.Mol:
        """
        Returns the molecule representation of the current `MolecularGraph`.
        """
        return self.molecule
