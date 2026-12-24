"""
Block-based HDF5 data loading for efficient training.

Directly iterating an HDF5 file one sample at a time is very slow because each
read incurs disk-access overhead.  `BlockDataLoader.__iter__` therefore loads on
two levels: it reads a large contiguous *block* of rows into RAM, then slices
shuffled mini-batches out of that block, densifying and casting each one to the
float32 the model consumes.  Both levels are shuffled, and both live in that one
generator.

The HDF5 stores `edges` and the action probabilities sparsely (see
`DataProcessor`), so the block held in RAM is the sparse form and only the
mini-batch is made dense.  The model is unchanged and still receives dense
tensors; this is a storage and loading change, not a model change.

Classes
-------
  BlockDataLoader      -- drop-in replacement for torch.utils.data.DataLoader
  HDFDataset           -- thin wrapper around an HDF5 file exposing the
                          (nodes, edges, action probabilities) tensors as a Dataset
"""

# load general packages and functions
from typing import Dict, Iterator, List, Tuple

import h5py
import numpy as np
import torch


def _shuffled_order(n: int) -> torch.Tensor:
    """
    A random permutation of ``range(n)``, drawn from the global RNG exactly as
    the ``DataLoader`` that used to produce this order drew it, so that a run
    under a fixed ``torch.manual_seed`` still sees the same blocks and the same
    rows in the same batches as it did before the nested ``DataLoader``s were
    removed.  Checked batch for batch against the old nesting on
    ``dev_zinc/split_scaffold/train.h5``; it makes this a memory change only,
    rather than one that also silently reorders every training run.

    Two draws, because the ``DataLoader`` made two. The first is the one it
    spent on ``_base_seed``, which only ever reaches worker processes and so
    does nothing here, but it advances the global RNG and the permutation that
    follows depends on where that RNG stands. The second is ``RandomSampler``'s:
    one int64 seeding a throwaway generator, which is why this is not simply
    ``torch.randperm(n)``.
    """
    torch.empty((), dtype=torch.int64).random_()
    seed = int(torch.empty((), dtype=torch.int64).random_().item())
    generator = torch.Generator()
    generator.manual_seed(seed)
    return torch.randperm(n, generator=generator)


def _select_entries(
    offsets: torch.Tensor, rows: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Picks the ragged entries belonging to ``rows`` out of a block.

    Args:
        offsets: Block-local offsets, length ``n_block_rows + 1``.  Row *i* owns
                 ``entries[offsets[i]:offsets[i + 1]]``.
        rows:    Block-local row indices wanted, in the order wanted.

    Returns:
        batch_row: For each selected entry, its position within ``rows``.
        entry_idx: For each selected entry, its index in the block's entry table.

    Vectorized rather than a Python loop over rows, because this runs once per
    mini-batch per ragged dataset and a batch is a thousand rows.
    """
    starts = offsets[:-1][rows]
    counts = offsets[1:][rows] - starts
    total = int(counts.sum())
    if total == 0:
        empty = torch.zeros(0, dtype=torch.long)
        return empty, empty

    batch_row = torch.repeat_interleave(
        torch.arange(rows.shape[0], dtype=torch.long), counts
    )
    # Position of each selected entry within its own row, recovered by
    # subtracting where that row's selection began in the output.
    out_start = torch.cumsum(counts, dim=0) - counts
    entry_idx = (
        torch.arange(total, dtype=torch.long) - out_start[batch_row] + starts[batch_row]
    )
    return batch_row, entry_idx


class BlockDataLoader(torch.utils.data.DataLoader):
    """
    Two-level DataLoader that reads HDF5 data in large blocks for efficiency.

    Instead of hitting disk once per sample (as a vanilla DataLoader would do
    with an HDF5-backed dataset), ``BlockDataLoader`` reads ``block_size`` rows
    at a time into RAM and then serves ``batch_size`` mini-batches from that
    in-memory block before loading the next one.

    Args:
        dataset:    An ``HDFDataset`` instance.
        batch_size: Number of samples per training mini-batch.
        block_size: Number of HDF5 rows loaded into RAM at once.
        shuffle:    Whether to shuffle blocks and samples within each block.
        n_workers:  Must be 0. The HDF5 handle is neither picklable nor
                    fork-safe; see __init__ for why anything else is refused.
        pin_memory: Pin loaded tensors in page-locked memory for faster
                    CPU→GPU transfers. CUDA only.
    """

    def __init__(
        self,
        dataset: torch.utils.data.Dataset,
        batch_size: int = 100,
        block_size: int = 10000,
        shuffle: bool = True,
        n_workers: int = 0,
        pin_memory: bool = False,
    ) -> None:

        # `HDFDataset` holds live h5py objects, which neither of the two
        # process-start methods handles safely, in opposite ways:
        #
        #   spawn (macOS default): the dataset is pickled to reach the worker,
        #       and h5py objects cannot be pickled, so this fails immediately.
        #   fork (Linux default):  nothing is pickled, so every worker inherits
        #       the same open HDF5 file descriptor. libhdf5 is not fork-safe and
        #       concurrent reads through an inherited handle are undefined; the
        #       likely result is garbled node and edge tensors rather than a
        #       crash, which trains a model on corrupt graphs and reports a
        #       plausible loss.
        #
        # The second is the dangerous one and it is invisible on this laptop.
        # Refuse up front rather than leave it armed. Closing this properly
        # means opening the file lazily inside each worker.
        if n_workers:
            raise ValueError(
                f"n_workers: {n_workers} is not supported. The HDF5 dataset "
                "keeps an open file handle, which cannot be pickled for a "
                "spawned worker and is not fork-safe for a forked one, where "
                "it corrupts the loaded graphs silently.\n"
                "Set n_workers: 0. Use block_size to control loading cost "
                "instead."
            )

        assert block_size >= batch_size, "Block size should be >= batch size."

        # define variables to be used throughout dataloading
        self.dataset = dataset  # `HDFDataset` object
        self.batch_size = batch_size  # `int`
        self.block_size = block_size  # `int`
        self.shuffle = shuffle  # `bool`
        self.n_workers = n_workers  # `int`
        self.pin_memory = pin_memory  # `bool`

    def __iter__(self) -> Iterator[List[torch.Tensor]]:

        n_rows = len(self.dataset)
        n_blocks = (n_rows + self.block_size - 1) // self.block_size

        # Blocks are read in a shuffled order, and the rows inside each block
        # are shuffled again below -- the two levels this loader has always
        # shuffled. The block indices are iterated here rather than through a
        # `DataLoader` wrapping a block-returning `Dataset`, because that
        # DataLoader's default collate stacked the single block it was handed
        # into a fresh tensor, holding a second copy of the whole block while it
        # did so, and it bought nothing but a leading batch dimension of 1 that
        # then had to be squeezed back off.
        block_order = (
            _shuffled_order(n_blocks) if self.shuffle else torch.arange(n_blocks)
        )

        for block_idx in block_order.tolist():
            start = block_idx * self.block_size
            end = min(start + self.block_size, n_rows)

            # The block is the SPARSE form: dense int8 node features, plus one
            # entry table per ragged dataset. Densifying a block instead would
            # restore the cost this format exists to remove -- at 300 nodes a
            # dense row is about 604 KB against about 10 KB here, which is the
            # difference between a 60 GB block and a 1 GB one at the default
            # `block_size`. `block_size` is the documented knob for loading
            # cost, so it has to mean the stored size.
            block = self.dataset.read_block(start, end)

            n_block_rows = end - start
            row_order = (
                _shuffled_order(n_block_rows)
                if self.shuffle
                else torch.arange(n_block_rows)
            )

            # The remainder batch is kept rather than dropped: `__len__` below
            # counts it, and dropping it would silently discard training data.
            for batch_start in range(0, n_block_rows, self.batch_size):
                rows = row_order[batch_start : batch_start + self.batch_size]
                batch = self.dataset.densify(block, rows)
                # Pinning after the cast, since pinning the integer rows and
                # then casting them would allocate the float32 batch the
                # training loop actually transfers in ordinary pageable memory.
                if self.pin_memory:
                    batch = [tensor.pin_memory() for tensor in batch]
                yield batch

    def __len__(self) -> int:
        # returns the number of batches in the DataLoader
        n_blocks = len(self.dataset) // self.block_size
        n_rem = len(self.dataset) % self.block_size
        n_batch_per_block = (self.block_size + self.batch_size - 1) // self.batch_size
        n_last = (n_rem + self.batch_size - 1) // self.batch_size
        return n_batch_per_block * n_blocks + n_last


class HDFDataset(torch.utils.data.Dataset):
    """
    Reads a preprocessed split written by `DataProcessor`.

    The file holds `nodes` dense, and `edges` and the action probabilities as a
    flat entry table plus one offset per row.  Two readers, with different jobs:

      `read_block` returns a contiguous span of rows in the stored sparse form,
      which is what `BlockDataLoader` keeps in RAM, and `densify` turns a
      selection of those rows into the dense float32 tensors the model consumes.

      `__getitem__` returns dense rows in the stored dtypes, for the tests and
      for anything that wants one row rather than a training batch.

    The dimensions needed to densify are read from the file's own attributes
    rather than from the job configuration, so a split describes itself and a
    file written under different dimensions is detectable.
    """

    def __init__(self, path: str, target_max_n_nodes: int | None = None) -> None:

        self.path = path
        # read-only: the loader never writes, "r+" needlessly failed on
        # read-only dataset directories and made swmr a no-op warning
        hdf_file = h5py.File(self.path, "r", swmr=True)
        self.hdf_file = hdf_file

        required = (
            "max_n_nodes",
            "n_node_features",
            "n_edge_features",
            "dim_action_probs",
        )
        missing = [name for name in required if name not in hdf_file.attrs]
        if missing:
            # A bare KeyError here reads as `KeyError: 'max_n_nodes'` and says
            # nothing about why. These attributes are written by
            # `DataProcessor.create_datasets`, so a file without them was
            # written before `edges` and the action probabilities were stored
            # sparsely, and there is no migration -- the datasets themselves are
            # a different shape.
            raise ValueError(
                f"{self.path} is missing the dataset attributes "
                f"{missing}, so it was written before sparse graph storage.\n"
                "The format changed with no migration path: re-run the "
                "`preprocess` job for this split set."
            )
        self.source_max_n_nodes = int(hdf_file.attrs["max_n_nodes"])
        self.n_node_features = int(hdf_file.attrs["n_node_features"])
        self.n_edge_features = int(hdf_file.attrs["n_edge_features"])
        self.source_dim_action_probs = int(hdf_file.attrs["dim_action_probs"])

        if target_max_n_nodes is not None and target_max_n_nodes != self.source_max_n_nodes:
            if target_max_n_nodes < self.source_max_n_nodes:
                raise ValueError(
                    f"target_max_n_nodes ({target_max_n_nodes}) is smaller than "
                    f"the preprocessed HDF5 max_n_nodes ({self.source_max_n_nodes}) "
                    f"in {self.path}. Datasets can be zero-padded upward on the "
                    "fly, never truncated."
                )
            # Derive f_add_elems per node from the flat APD width:
            # dim_action_probs = max_n_nodes * (f_add_elems + n_edge_features) + 1
            per_node = (self.source_dim_action_probs - 1) // self.source_max_n_nodes
            if per_node * self.source_max_n_nodes + 1 != self.source_dim_action_probs:
                raise ValueError(
                    f"dim_action_probs ({self.source_dim_action_probs}) in "
                    f"{self.path} is not compatible with max_n_nodes "
                    f"({self.source_max_n_nodes})."
                )
            self._f_add_elems = per_node - self.n_edge_features
            self.max_n_nodes = int(target_max_n_nodes)
            self.dim_action_probs = self.max_n_nodes * per_node + 1
        else:
            self._f_add_elems = (
                (self.source_dim_action_probs - 1) // self.source_max_n_nodes
                - self.n_edge_features
            )
            self.max_n_nodes = self.source_max_n_nodes
            self.dim_action_probs = self.source_dim_action_probs

        self.nodes = hdf_file.get("nodes")
        self.edges_entries = hdf_file.get("edges_entries")
        self.edges_offset = hdf_file.get("edges_offset")
        self.action_probs_index = hdf_file.get("action_probs_index")
        self.action_probs_count = hdf_file.get("action_probs_count")
        self.action_probs_offset = hdf_file.get("action_probs_offset")

        # Optional conditioning dataset (None for unconditional models).
        self.condition_vector = hdf_file.get("condition_vector")

        # get the number of elements in the dataset
        self.n_subgraphs = self.nodes.shape[0]

    def _read_ragged(
        self,
        entries: Dict[str, h5py.Dataset],
        offset: h5py.Dataset,
        start: int,
        end: int,
    ) -> Dict[str, torch.Tensor]:
        """
        Reads the entries of rows ``start:end`` plus their block-local offsets.

        Only the span the block needs is read, and the offsets are rebased onto
        it, so a block never touches the rest of the entry table.
        """
        absolute = torch.from_numpy(np.asarray(offset[start : end + 1], dtype=np.int64))
        lo, hi = int(absolute[0]), int(absolute[-1])
        block = {
            name: torch.from_numpy(np.asarray(dataset[lo:hi]))
            for name, dataset in entries.items()
        }
        block["offsets"] = absolute - lo
        return block

    def read_block(self, start: int, end: int) -> dict:
        """
        Reads rows ``start:end`` in the stored sparse form.

        Args:
            start: First row of the block.
            end:   One past the last row of the block.
        """
        block = {
            "nodes": torch.from_numpy(np.asarray(self.nodes[start:end])),
            "edges": self._read_ragged(
                {"entries": self.edges_entries}, self.edges_offset, start, end
            ),
            "action_probs": self._read_ragged(
                {
                    "index": self.action_probs_index,
                    "count": self.action_probs_count,
                },
                self.action_probs_offset,
                start,
                end,
            ),
        }
        if self.condition_vector is not None:
            block["condition_vector"] = torch.from_numpy(
                np.asarray(self.condition_vector[start:end])
            )
        return block

    def densify(self, block: dict, rows: torch.Tensor) -> List[torch.Tensor]:
        """
        Turns a selection of a block's rows into the dense float32 tensors the
        model consumes.

        Args:
            block: A block from `read_block`.
            rows:  Block-local row indices, in the order wanted.

        Returns:
            [nodes, edges, action_probs] and, for a conditional dataset,
            the condition vector, with a leading dimension of ``len(rows)``.
        """
        n_rows = rows.shape[0]
        pad_nodes = self.max_n_nodes > self.source_max_n_nodes

        if pad_nodes:
            nodes = torch.zeros(
                n_rows,
                self.max_n_nodes,
                self.n_node_features,
                dtype=torch.float32,
            )
            nodes[:, : self.source_max_n_nodes, :] = block["nodes"][rows].to(
                torch.float32
            )
        else:
            nodes = block["nodes"][rows].to(torch.float32)

        edges = torch.zeros(
            n_rows,
            self.max_n_nodes,
            self.max_n_nodes,
            self.n_edge_features,
            dtype=torch.float32,
        )
        batch_row, entry_idx = _select_entries(block["edges"]["offsets"], rows)
        if entry_idx.numel():
            entries = block["edges"]["entries"][entry_idx].to(torch.long)
            node_i, node_j, bond_type = entries[:, 0], entries[:, 1], entries[:, 2]
            # Only one direction of each bond is stored; the edge feature tensor
            # the model expects is symmetric, so both are written back here.
            edges[batch_row, node_i, node_j, bond_type] = 1.0
            edges[batch_row, node_j, node_i, bond_type] = 1.0

        action_probs = torch.zeros(n_rows, self.dim_action_probs, dtype=torch.float32)
        batch_row, entry_idx = _select_entries(block["action_probs"]["offsets"], rows)
        if entry_idx.numel():
            index = block["action_probs"]["index"][entry_idx].to(torch.long)
            if pad_nodes:
                # Remap flat APD indices from source_max_n_nodes layout to
                # max_n_nodes layout:
                #   f_add  [0, src_add_end)          -> unchanged
                #   f_conn [src_add_end, src_term)   -> shifted by +(T - D) * f_add_elems
                #   f_term [src_term]                -> dst_term
                src_add_end = self.source_max_n_nodes * self._f_add_elems
                dst_add_end = self.max_n_nodes * self._f_add_elems
                src_term = self.source_dim_action_probs - 1
                dst_term = self.dim_action_probs - 1
                remapped = index.clone()
                is_term = index == src_term
                is_conn = (index >= src_add_end) & (~is_term)
                remapped[is_conn] = index[is_conn] - src_add_end + dst_add_end
                remapped[is_term] = dst_term
                index = remapped
            count = block["action_probs"]["count"][entry_idx].to(torch.float32)
            action_probs[batch_row, index] = count

        batch = [nodes, edges, action_probs]
        if "condition_vector" in block:
            batch.append(block["condition_vector"][rows].to(torch.float32))
        return batch

    def __getitem__(self, idx: int) -> Tuple:
        """
        Returns dense rows in the dtypes they are stored in.

        `idx` may be an int or a slice. `BlockDataLoader` does not use this --
        it reads sparse blocks and densifies mini-batches -- so nothing here is
        on the training path; densifying a whole block at float32 is exactly the
        cost the sparse format exists to avoid.
        """
        if isinstance(idx, slice):
            start, stop, step = idx.indices(self.n_subgraphs)
            if step != 1:
                raise ValueError(f"step {step} is not supported; use step 1.")
        else:
            start, stop = int(idx), int(idx) + 1

        block = self.read_block(start, stop)
        rows = torch.arange(stop - start, dtype=torch.long)
        dense = self.densify(block, rows)

        # Back to the stored dtypes: `densify` casts to float32 for the model,
        # and this reader's callers want the rows as the file holds them.
        dtypes = [torch.int8, torch.int8, torch.int16, torch.float32]
        out = [tensor.to(dtype) for tensor, dtype in zip(dense, dtypes)]
        if not isinstance(idx, slice):
            out = [tensor[0] for tensor in out]
        return tuple(out)

    def __len__(self) -> int:
        # returns the number of graphs in the dataset
        return self.n_subgraphs
