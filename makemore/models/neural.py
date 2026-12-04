from .base import Model
import torch
from makemore.encoding import Encoding
import torch.nn.functional as F


class NeuralNetModel(Model):
    def __init__(self, enc: Encoding, words: list[str]) -> None:
        self.enc = enc

        # Create training set from bigrams
        # Seeing x[i] should predict y[i] as the next token
        xs, ys = [], []

        for w in words:
            chs = ["."] + list(w) + ["."]
            for ch1, ch2 in zip(chs, chs[1:]):
                ix1, ix2 = enc.stoi[ch1], enc.stoi[ch2]

                xs.append(ix1)
                ys.append(ix2)

        xs = torch.tensor(xs)
        ys = torch.tensor(ys)
        self.W = torch.randn((27, 27), requires_grad=True)

        num = xs.nelement()

        # gradient descent
        for k in range(100):

            xenc = F.one_hot(xs, num_classes=27).float()
            # Weights
            # Forward pass
            logits = xenc @ self.W  # log-counts
            counts = logits.exp()  # equivalent to N in bigram model
            probs = counts / counts.sum(1, keepdim=True)

            loss = -probs[torch.arange(num), ys].log().mean()

            # backward pass
            self.W.grad = None
            loss.backward()
            # update
            self.W.data += -50 * self.W.grad

            print(f"{loss.item()}")

    def sample(self, g: torch.Generator | None) -> str:
        ix = 0
        out = []
        while True:
            # neural net sampling
            xenc = F.one_hot(torch.tensor([ix]), num_classes=27).float()
            logits = xenc @ self.W
            counts = logits.exp()
            p = counts / counts.sum(1, keepdim=True)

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
