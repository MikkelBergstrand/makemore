import argparse
import torch
import matplotlib.pyplot as plt

from makemore.encoding import Encoding
from makemore.models.mlp import MLPModel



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
