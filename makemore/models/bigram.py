import torch
from .base import Model
from makemore.encoding import Encoding

class BigramModel(Model):
    def __init__(self, enc: Encoding, words: list[str]) -> None:
        self.N = torch.zeros((Encoding.N, Encoding.N), dtype=torch.int32)
        self.enc = enc

        for w in words:
            chs = ["."] + list(w) + ["."]
            for ch1, ch2 in zip(chs, chs[1:]):
                idx1, idx2 = enc.stoi[ch1], enc.stoi[ch2]
                self.N[idx1, idx2] += 1

        # Construct Bigram model
        # Lookup P[a, b] is the likelihood that b follows a, according to the model.
        # Model Smoothing: avoid 0 probability to avoid divisions by zero
        self.P = (self.N + 1).float()

        # Want to divide each _row_ by the sum of the row.
        # dim=1 sums across the columns, so that dimension is collapsed, resulting in a (27, 1) column vector
        # keepdim=True makes it so that torch does not squeeze the result to a (27, ), a 1D-vector
        #
        # By torch broadcasting rules (27, 27) / (27, 1) is allowed, as the column dimension 1
        # is stretched out so that we get a (27, 27) tensor for element-wise division
        self.P /= self.P.sum(dim=1, keepdim=True)

    def calculate_loss(self, words: list[str]) -> float:
        # GOAL: maximize probability of the data wrt. model parameters
        # equivalent to maximizing log likelihood
        # equivalent to minimize negative log likelihood
        # equivalent to minimize average negative log likelihood
        log_likelihood = 0.0
        n = 0
        for w in words:
            chs = ["."] + list(w) + ["."]
            for ch1, ch2 in zip(chs, chs[1:]):
                idx1, idx2 = self.enc.stoi[ch1], self.enc.stoi[ch2]
                prob = self.P[idx1, idx2]
                n += 1
                log_likelihood += torch.log(prob)
        return float(-log_likelihood / n)

    def sample(self, g: torch.Generator | None) -> str:
        ix = 0
        out = []
        while True:
            # bigram model
            p = self.P[ix]

            # neural net sampling
            # xenc = F.one_hot(torch.tensor([ix]), num_classes=27).float()
            # logits = xenc @ W
            # counts = logits.exp()
            # p = counts / counts.sum(1, keepdim=True)

            # Sample index in row from randomly distributed row (row sums to 1)
            ix = int(
                torch.multinomial(
                    p, num_samples=1, replacement=True, generator=g
                ).item()
            )
            out.append(self.enc.itos[ix])

            if ix == 0:
                break

        return "".join(out)

