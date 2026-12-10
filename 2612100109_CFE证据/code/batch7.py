"""Cache store + padded candidate batches (round 7). Candidate row r = 2 * item_index + j (display order j = 0, 1)."""
import torch
from torch.nn.utils.rnn import pad_sequence


class Store:
    def __init__(self, cache, device):
        self.ids = cache["ids"]
        self.ix = {i: n for n, i in enumerate(self.ids)}
        self.dev = device
        self.V, self.VF, self.VS = cache["V"].to(device), cache["VF"].to(device), cache["VS"].to(device)
        self.QT, self.CT = cache["QT"].to(device), cache["CT"].to(device)
        self.voff, self.qoff, self.coff = cache["voff"].tolist(), cache["qoff"].tolist(), cache["coff"].tolist()
        assert len(self.qoff) == len(self.coff) == 2 * len(self.ids) + 1 and len(self.voff) == len(self.ids) + 1

    def batch(self, rows, mem_of=None, null_mem=False):
        """rows: candidate rows. mem_of: optional {item_index: item_index} memory replacement; null_mem: drop all values."""
        V, VF, VS, QT, CT = [], [], [], [], []
        for r in rows:
            it = r // 2
            m = mem_of.get(it, it) if mem_of else it
            a, b = self.voff[m], self.voff[m + 1]
            if null_mem:
                b = a + 1                                   # placeholder slot, masked below
            V.append(self.V[a:b]); VF.append(self.VF[a:b]); VS.append(self.VS[a:b])
            QT.append(self.QT[self.qoff[r]:self.qoff[r + 1]]); CT.append(self.CT[self.coff[r]:self.coff[r + 1]])
        lens = lambda xs: torch.tensor([len(x) for x in xs], device=self.dev)
        mask = lambda xs: torch.arange(max(len(x) for x in xs), device=self.dev)[None] < lens(xs)[:, None]
        vmask = mask(V)
        if null_mem:
            vmask = torch.zeros_like(vmask)
        return {"V": pad_sequence(V, batch_first=True).float(), "VF": pad_sequence(VF, batch_first=True).float(),
                "VS": pad_sequence(VS, batch_first=True).long(), "vmask": vmask,
                "QT": pad_sequence(QT, batch_first=True).float(), "qmask": mask(QT),
                "CT": pad_sequence(CT, batch_first=True).float(), "cmask": mask(CT)}
