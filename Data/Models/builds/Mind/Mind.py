
import torch
import numpy as np
import torch.nn.functional as F
import torch.nn as nn

class Normalize(torch.nn.Module):

    def __init__(self) -> None:
        super().__init__()
        
    def forward(self, x: torch.Tensor, stats: torch.Tensor) -> torch.Tensor:
        if stats.numel() == 4:
            return (x - stats[0]) / (stats[1] - stats[0] + 1e-6)
        else:
            vmin = x.min()
            return (x - vmin) / (x.max() - vmin + 1e-6)
        
def _given(norms: list[torch.Tensor] | None) -> list[torch.Tensor]:
    given: list[torch.Tensor] = []
    if norms is not None:
        given = norms
    return given


def _pair_differences(x: torch.Tensor, pairs: list[list[int]], dilation: int) -> torch.Tensor:
    """For each pair of positions of a 3-wide neighbourhood (the first's, then the second's), ``x`` ({N, 1, ...},
    padded by ``dilation``) at the first minus ``x`` at the second: {N, pairs, ...}.

    Read by position, not by two convolutions of zeros and ones: on a GPU, PyTorch rounds a convolution's input to
    TF32 (10 bits), and the difference of two close values lost most of its digits."""
    dim = x.dim() - 2
    differences: list[torch.Tensor] = []
    for pair in pairs:
        first, second = x, x
        for d in range(dim):
            size = x.size(2 + d) - 2 * dilation
            first = first.narrow(2 + d, pair[d] * dilation, size)
            second = second.narrow(2 + d, pair[dim + d] * dilation, size)
        differences.append(first - second)
    return torch.cat(differences, 1)


def pdist_squared3D(x):
    xx = (x**2).sum(dim=1).unsqueeze(2)
    yy = xx.permute(0, 2, 1)
    dist = xx + yy - 2.0 * torch.bmm(x.permute(0, 2, 1), x)
    dist[dist != dist] = 0
    dist = torch.clamp(dist, 0.0, np.inf)
    return dist

class Mind3D(torch.nn.Module):
    def __init__(self, radius=2, dilation=2):
        super().__init__()
        self.radius = radius
        self.dilation = dilation
        six_neighbourhood = torch.Tensor([[0,1,1],
                                [1,1,0],
                                [1,0,1],
                                [1,1,2],
                                [2,1,1],
                                [1,2,1]]).long()
        
        dist = pdist_squared3D(six_neighbourhood.t().unsqueeze(0)).squeeze(0)
        x, y = torch.meshgrid(torch.arange(6), torch.arange(6), indexing='ij')
        mask = ((x > y).view(-1) & (dist == 2).view(-1))
        idx_shift1 = six_neighbourhood.unsqueeze(1).repeat(1,6,1).view(-1,3)[mask,:]
        idx_shift2 = six_neighbourhood.unsqueeze(0).repeat(6,1,1).view(-1,3)[mask,:]
        
        self.pairs = torch.cat((idx_shift1, idx_shift2), 1).tolist()

        self.rpad1 = nn.ReplicationPad3d(self.dilation)
        self.rpad2 = nn.ReplicationPad3d(self.radius)
        self.normalize = Normalize()
    
    def _variance(self, x: torch.Tensor, stats: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.normalize(x, stats)
        ssd = F.avg_pool3d(
            self.rpad2(_pair_differences(self.rpad1(x), self.pairs, self.dilation) ** 2),
            self.radius * 2 + 1, stride=1
        )  
        mind = ssd - torch.min(ssd, dim=1, keepdim=True)[0]
        return mind, torch.mean(mind, dim=1, keepdim=True)

    @torch.jit.export
    def norm_input(self, x: torch.Tensor, stats: torch.Tensor = torch.tensor([]), direction: torch.Tensor = torch.tensor([]), norms: list[torch.Tensor] | None = None) -> torch.Tensor:
        """The local variance whose mean over the image bounds it: what a pass over an image's regions averages
        for ``norms`` ([2, 1]: that mean, then its variance, unused)."""
        return self._variance(x, stats)[1]

    @torch.jit.export
    def norm_count(self, nb_layers: int) -> int:
        return 1

    def forward(self, x: torch.Tensor, nb_layers: torch.Tensor = torch.tensor([1]), stats: torch.Tensor = torch.tensor([]), direction: torch.Tensor = torch.tensor([]), norms: list[torch.Tensor] | None = None) -> list[torch.Tensor]:
        mind, mind_var = self._variance(x, stats)
        # MIND-SSC bounds the local variance by its mean over the image: given in ``norms`` for a region of one.
        given = _given(norms)
        mind_var_mean = mind_var.mean() if len(given) == 0 else given[0][0, 0].to(mind_var.dtype)
        mind_var = torch.clamp(mind_var, mind_var_mean * 0.001, mind_var_mean * 1000)
        # A batch of constant patches has mind_var_mean = 0, so both bounds are 0 and 0/0 = NaN.
        # The floor is the lower bound a whole image of mean variance 1e-3 already imposes on
        # its flat patches; such a patch yields the flat descriptor exp(0) = 1 instead.
        mind_var = torch.clamp(mind_var, min=1e-6)
        mind /= mind_var
        mind = torch.exp(-mind)
        return [mind]


def pdist_squared2D(x):
    xx = (x**2).sum(dim=1).unsqueeze(2)
    yy = xx.permute(0, 2, 1)
    dist = xx + yy - 2.0 * torch.bmm(x.permute(0, 2, 1), x)
    dist[dist != dist] = 0
    dist = torch.clamp(dist, 0.0, float('inf'))
    return dist


class Mind2D(nn.Module):
    def __init__(self, radius=2, dilation=2):
        super().__init__()
        self.radius = radius
        self.dilation = dilation

        cross_neigh = torch.tensor([
            [1, 0],
            [0, 1],
            [1, 2],
            [2, 1]
        ]).long()
        dist = pdist_squared2D(cross_neigh.t().unsqueeze(0)).squeeze(0)
        x, y = torch.meshgrid(torch.arange(4), torch.arange(4), indexing='ij')
        mask = ((x > y).view(-1) & (dist == 2).view(-1))

        idx_shift1 = cross_neigh.unsqueeze(1).repeat(1, 4, 1).view(-1, 2)[mask, :]
        idx_shift2 = cross_neigh.unsqueeze(0).repeat(4, 1, 1).view(-1, 2)[mask, :]
        self.pairs = torch.cat((idx_shift1, idx_shift2), 1).tolist()

        self.rpad1 = nn.ReplicationPad2d(dilation)
        self.rpad2 = nn.ReplicationPad2d(radius)
        self.normalize = Normalize()
        
    def _variance(self, x: torch.Tensor, stats: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.normalize(x, stats)
        ssd = F.avg_pool2d(
            self.rpad2(_pair_differences(self.rpad1(x), self.pairs, self.dilation) ** 2),
            self.radius * 2 + 1,
            stride=1
        )
        mind = ssd - torch.min(ssd, dim=1, keepdim=True)[0]
        return mind, torch.mean(mind, dim=1, keepdim=True)

    @torch.jit.export
    def norm_input(self, x: torch.Tensor, stats: torch.Tensor = torch.tensor([]), direction: torch.Tensor = torch.tensor([]), norms: list[torch.Tensor] | None = None) -> torch.Tensor:
        """The local variance whose mean over the image bounds it: what a pass over an image's regions averages
        for ``norms`` ([2, 1]: that mean, then its variance, unused)."""
        return self._variance(x, stats)[1]

    @torch.jit.export
    def norm_count(self, nb_layers: int) -> int:
        return 1

    def forward(self, x: torch.Tensor, nb_layers: torch.Tensor = torch.tensor([1]), stats: torch.Tensor = torch.tensor([]), direction: torch.Tensor = torch.tensor([]), norms: list[torch.Tensor] | None = None) -> list[torch.Tensor]:
        mind, mind_var = self._variance(x, stats)
        # MIND-SSC bounds the local variance by its mean over the image: given in ``norms`` for a region of one.
        given = _given(norms)
        mind_var_mean = mind_var.mean() if len(given) == 0 else given[0][0, 0].to(mind_var.dtype)
        mind_var = torch.clamp(mind_var, mind_var_mean * 0.001, mind_var_mean * 1000)
        # A batch of constant patches has mind_var_mean = 0, so both bounds are 0 and 0/0 = NaN.
        # The floor is the lower bound a whole image of mean variance 1e-3 already imposes on
        # its flat patches; such a patch yields the flat descriptor exp(0) = 1 instead.
        mind_var = torch.clamp(mind_var, min=1e-6)
        mind /= mind_var
        mind = torch.exp(-mind)
        return [mind]

if __name__ == "__main__":
    for r in [1,2]:
        for d in [1,2]:
            model = Mind2D(r,d)
            
            traced_script_module = torch.jit.script(model)
            traced_script_module.save("./R{}D{}_2D.pt".format(r, d))

            model = Mind3D(r,d)
            traced_script_module = torch.jit.script(model)
            traced_script_module.save("./R{}D{}_3D.pt".format(r, d))
