import pickle
from typing import List
import ast
import pandas as pd

import numpy as np
import torch as t
from torch.utils.data import Dataset
from pathlib import Path

def decompress(comp: t.Tensor, M: int): 
    """ Decompress packed genotype matrix back to (N, M). comp is shape (N, ceil(M/4)) dtype uint8 """ 
    N, _ = comp.shape 
    
    g0 = (comp >> 6) & 3 
    g1 = (comp >> 4) & 3 
    g2 = (comp >> 2) & 3 
    g3 = (comp ) & 3 
    
    decomp = t.stack([g0, g1, g2, g3], dim=2).view(N, -1) 
    
    return decomp[:, :M].to(t.uint8)

def load_pway_df(pway_path: str | Path):
    pway_df = pd.read_csv(pway_path, sep="\t")
    pway_df["genes"] = pway_df["genes"].apply(ast.literal_eval)

    return pway_df

class PwayDataset(Dataset):
    """Per-gene SNP windows for every gene that appears in the pathway TSV.

    Args:
        sample_ids: sample IDs to keep, as ``"ukb_<IID>"`` strings (``"ukb_"`` is
            prepended to the IIDs stored in ``gene_data_path`` before intersecting).
        max_seq: number of SNPs kept per gene (center crop for longer genes, pad for shorter).
        pway_path: pathway TSV with columns ``pathway`` and ``genes`` (stringified list
            of gene symbols), one row per pathway. Row order defines the pathway order.
        gene_data_path: ``raw_gene_data.pkl`` written by ``pm1.modalities.geno.data.gene_to_snps``.
    """
    def __init__(
        self,
        sample_ids: List[str],
        max_seq: int = 256,
        pad_val: float = -1.0,
        window: int = 50_000,
        pway_path: str | Path | None = None,
        gene_data_path: str | Path | None = None,
        meta_only: bool = False,
        trunc_indices: dict | None = None,
    ):
        if pway_path is None or gene_data_path is None:
            raise ValueError("PwayDataset requires both pway_path and gene_data_path.")
        self.max_seq = max_seq
        self.pad_val = pad_val
        self.window = window

        # load pway df
        pway_df = load_pway_df(pway_path)
        self.pways = pway_df["pathway"].values
        self.pway_genes = pway_df["genes"].values
        self.P = len(self.pways)
        print(f"Found {self.P} pathways...")

        # load gene data
        with open(gene_data_path, "rb") as f:
            data = pickle.load(f)

        raw = data["data"]
        if meta_only:
            # Strip the large "X" arrays — only pos/len are needed for snp_pos and ptog_map
            self.gene_data = {g: {k: v for k, v in d.items() if k != "X"} for g, d in raw.items()}
        else:
            self.gene_data = raw
        self.genes = np.array(list(self.gene_data.keys()))
        self.gene_lens = np.array([int(self.gene_data[g]["len"]) for g in self.genes], dtype=np.int32) 
        self.G = len(self.genes)
        print(f"Found {self.G} genes. Avg gene length: {self.gene_lens.mean():.2f}, max {max(self.gene_lens)}, min {min(self.gene_lens)}")

        # align samples
        gene_sids = np.array([f"ukb_{x}" for x in data["sample_ids"]])
        sid_to_idx = {sid: i for i, sid in enumerate(gene_sids)}
        self.split_idxs = np.array([sid_to_idx[sid] for sid in sample_ids if sid in sid_to_idx], dtype=np.int64)
        self.sids = gene_sids[self.split_idxs]
        print(f"Intersection yields {len(self.sids)} sample ids.")
        self.trunc_indices: dict = trunc_indices or {}  # gene -> np.ndarray of SNP indices

    def __len__(self):
        return len(self.split_idxs)

    def __getitem__(self, idx):
        return int(self.split_idxs[idx])

    def get_ptogmap(self):
        # build pathway to gene mapping
        gene_to_gidx = {g: i for i, g in enumerate(self.genes)}
        g_masks = []
        for glist in self.pway_genes:
            mask = np.zeros(self.G, dtype=np.bool_)
            for g in glist:
                if g in gene_to_gidx:
                    mask[gene_to_gidx[g]] = True
            g_masks.append(mask)
        ptog_map = np.stack(g_masks, axis=0)  # (P, G)

        return ptog_map

    def get_snp_pos(self):
        pos = t.zeros((self.G, self.max_seq), dtype=t.float32)
        for idx, g in enumerate(self.genes):
            M = int(self.gene_lens[idx])
            all_pos = self.gene_data[g]["pos"]

            if g in self.trunc_indices:
                sel = self.trunc_indices[g]
                abs_pos = t.tensor([all_pos[i] for i in sel], dtype=t.long)
                L = len(sel)
                anchor = L // 2
                rel_pos = (abs_pos - abs_pos[anchor]) / self.window
                pos[idx, :L] = rel_pos
            elif M >= self.max_seq:
                start = (M - self.max_seq) // 2
                end = start + self.max_seq
                abs_pos = t.tensor(all_pos[start:end], dtype=t.long)
                anchor = self.max_seq // 2
                rel_pos = (abs_pos - abs_pos[anchor]) / self.window
                pos[idx] = rel_pos
            else:
                abs_pos = t.tensor(all_pos, dtype=t.long)
                anchor = M // 2
                rel_pos = (abs_pos - abs_pos[anchor]) / self.window
                pos[idx, :M] = rel_pos

        return pos
    
    def get_collate_fn(self):
        gene_data = [data["X"] for _, data in self.gene_data.items()]
        pad_val = self.pad_val
        max_seq = self.max_seq
        gene_lens = self.gene_lens
        genes = self.genes
        G = self.G
        trunc_indices = self.trunc_indices  # captured at collate-fn creation time

        def collate_fn(batch):
            B = len(batch)
            batch_idxs = np.array(batch, dtype=np.int64)

            X_out = t.full((B, G, max_seq), pad_val, dtype=t.float16)
            M_out = t.zeros((B, G, max_seq), dtype=t.float16)

            for g in range(G):
                M = int(gene_lens[g])
                packed_g = gene_data[g][batch_idxs]
                decomp_g = decompress(packed_g, M=M).to(t.bfloat16)

                gene_name = genes[g]
                if gene_name in trunc_indices:
                    sel = t.from_numpy(trunc_indices[gene_name]).long()
                    X_out[:, g, :len(sel)] = decomp_g[:, sel]
                    M_out[:, g, :len(sel)] = 1.0
                elif M >= max_seq:
                    start = (M - max_seq) // 2
                    X_out[:, g, :] = decomp_g[:, start:start + max_seq]
                    M_out[:, g, :] = 1.0
                else:
                    X_out[:, g, :M] = decomp_g
                    M_out[:, g, :M] = 1.0

            return X_out, M_out
        return collate_fn
