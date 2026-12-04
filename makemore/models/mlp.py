from .base import Model
import torch
from makemore.encoding import Encoding
import torch.nn.functional as F

from makemore.nn import Linear, Tanh, BatchNorm, Layer
import random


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

    def __init_datasets(self, words: list[str]):
        random.seed(42)
        random.shuffle(words)
        n1 = int(0.8 * len(words))
        n2 = int(0.9 * len(words))

        self.Xtr, self.Ytr = self.build_dataset(words[:n1])
        self.Xdev, self.Ydev = self.build_dataset(words[n1:n2])
        self.Xte, self.Yte = self.build_dataset(words[n2:])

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

        self.__init_datasets(words)

        self.C = torch.randn(
            (Encoding.N, emb_size),
            generator=g,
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
