import argparse
from enum import Enum, StrEnum
import torch
import random
from makemore.nn import Layer, Linear, Tanh, BatchNorm
import torch.nn.functional as F
import matplotlib.pyplot as plt
from torch.overrides import TorchFunctionMode


class Model:
    def calculate_loss(self, words: list[str]) -> float:
        raise NotImplementedError()

    def sample(self, g: torch.Generator | None) -> str:
        raise NotImplementedError()


class Encoding:
    N = 27

    def __init__(self, words: list[str]) -> None:
        chars = sorted(set("".join(words)))
        self.stoi = {s: i + 1 for i, s in enumerate(chars)}
        self.stoi["."] = 0
        self.itos = {i: s for s, i in self.stoi.items()}
        pass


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


class MLPModel(Model):

    def build_dataset(
        self,
        words: list[str],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        X, Y = [], []
        for w in words:
            context = [0] * self.block_size
            for ch in w + ".":
                ix = self.enc.stoi[ch]
                X.append(context)
                Y.append(ix)
                context = context[1:] + [ix]  # crop and append

        X = torch.tensor(X)  # (N_ex, Block_size)
        Y = torch.tensor(Y)  # (N_ex)
        return X, Y

    def evaluate_loss(self, X: torch.Tensor, Y: torch.Tensor) -> torch.Tensor:
        emb = self.C[X]
        x = emb.view(emb.shape[0], -1)
        for layer in self.layers:
            x = layer(x)

        return F.cross_entropy(x, Y)

    def __init__(
        self,
        enc: Encoding,
        words: list[str],
        g: torch.Generator | None,
        block_size=3,
        emb_size=10,
        n_hidden=200,
    ) -> None:
        self.enc = enc
        self.block_size = block_size
        self.generator = g

        random.seed(42)
        random.shuffle(words)
        n1 = int(0.8 * len(words))
        n2 = int(0.9 * len(words))

        self.Xtr, self.Ytr = self.build_dataset(words[:n1])
        self.Xdev, self.Ydev = self.build_dataset(words[n1:n2])
        self.Xte, self.Yte = self.build_dataset(words[n2:])

        self.C = torch.randn(
            (Encoding.N, emb_size), generator=g
        )  # Embedding matrix: scales from 27 to emb_size dimensions

        # Note no bias on pre-BN layers, as this handled by BN
        self.layers: list[Layer] = [
            Linear(emb_size * block_size, n_hidden, bias=False, g=g),
            BatchNorm(n_hidden, momentum=0.001),
            Tanh(),
            Linear(n_hidden, Encoding.N, g=g),
        ]

        with torch.no_grad():
            assert isinstance(self.layers[-1], Linear)
            self.layers[-1].weights *= 0.1
            for layer in self.layers[:-1]:
                if isinstance(layer, Linear):
                    layer.weights *= 5 / 3

        self.parameters = [self.C] + [p for l in self.layers for p in l.parameters()]

        for p in self.parameters:
            p.requires_grad = True

        print(f"Number of parameters: {sum(p.nelement() for p in self.parameters)}")

    def train(self, n_train: int):
        for l in self.layers:
            l.training = True

        for k in range(n_train):
            # --- Forward pass --- #

            # minibatch construction
            ix = torch.randint(0, self.Xtr.shape[0], (32,))
            loss = self.evaluate_loss(self.Xtr[ix], self.Ytr[ix])

            # --- Backprop --- #
            for p in self.parameters:
                p.grad = None

            loss.backward()
            lr = 0.1 if k < n_train / 2 else 0.01
            for p in self.parameters:
                p.data += -lr * p.grad

            if k % 100 == 0:
                print(f"Loss at step {k} = {loss.item()}")

        for l in self.layers:
            l.training = False

        training_loss = self.evaluate_loss(self.Xtr, self.Ytr)
        print(f"Training set loss after training: {training_loss.item()}")

        val_loss = self.evaluate_loss(self.Xdev, self.Ydev)
        print(f"Validation set loss after training: {val_loss.item()}")

        test_loss = self.evaluate_loss(self.Xte, self.Yte)
        print(f"Test set loss after training: {test_loss.item()}")

    def sample(self, g: torch.Generator | None) -> str:
        out = ""
        context = [0] * self.block_size
        while True:
            emb = self.C[torch.tensor([context])]
            x = emb.view(emb.shape[0], -1)

            for layer in self.layers:
                x = layer(x)

            probs = F.softmax(x, dim=1)
            ix = int(
                torch.multinomial(
                    probs, num_samples=1, replacement=True, generator=g
                ).item()
            )
            context = context[1:] + [ix]
            out += self.enc.itos[ix]
            if ix == 0:
                break

        return out


def read_names(file_path: str) -> list[str]:
    with open(file_path, "r") as f:
        return f.read().splitlines()


def viz_bigram_distribution(
    N: torch.Tensor, itos: dict[int, str], stoi: dict[str, int]
):
    plt.figure(figsize=(24, 24))
    plt.imshow(N, cmap="Blues")
    for i in range(Encoding.N):
        for j in range(Encoding.N):
            chstr = itos[i] + itos[j]
            plt.text(j, i, chstr, fontsize=8, ha="center", va="bottom", color="gray")
            plt.text(
                j,
                i,
                str(N[i, j].item()),
                fontsize=8,
                ha="center",
                va="top",
                color="gray",
            )
    plt.axis("off")
    plt.show()


if __name__ == "__main__":
    argp = argparse.ArgumentParser()
    argp.add_argument("--filename", required=False, type=str, default="names.txt")
    argp.add_argument("--type", required=False, type=str, default="neural")
    argp.add_argument("--k", required=False, type=int, default=0)

    args = argp.parse_args()

    words = read_names(args.filename)

    g = torch.Generator().manual_seed(2147483647)

    encoding = Encoding(words)
    mlp = MLPModel(encoding, words, g=g)
    mlp.train(args.k)

    for i in range(10):
        print(mlp.sample(g))
