import torch

class Model:
    def calculate_loss(self, words: list[str]) -> float:
        raise NotImplementedError()

    def sample(self, g: torch.Generator | None) -> str:
        raise NotImplementedError()