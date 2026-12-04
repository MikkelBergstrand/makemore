import torch


class Layer:
    def __init__(self) -> None:
        self.out = torch.tensor(0)
        self.training = True

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError()

    def parameters(self) -> list[torch.Tensor]:
        raise NotImplementedError()


class Linear(Layer):
    def __init__(
        self, fan_in: int, fan_out: int, bias=True, g: torch.Generator | None = None
    ) -> None:
        super().__init__()
        # The initial loss should be closer to uniform
        # We want a low initial loss, rather than the network being confidently wrong
        # We have h = tanh(emb @ W + b)
        # When h is far from 0, the gradient of tanh is approx. 0,
        # the node is then at risk of being "dead", as the gradient is squashed to zero
        # In fact, for a single node, if all weights to it have gradients 0, the node is dead,
        # and will never update.
        # This motivates low initial values of W1 and b1
        # The weight gain is deduced in the "Kaiming init" paper
        self.weights = torch.randn((fan_in, fan_out), generator=g) / fan_in**0.5

        self.biases = torch.zeros(fan_out) if bias else None

    def __call__(self, input: torch.Tensor) -> torch.Tensor:
        self.out = input @ self.weights
        if self.biases is not None:
            self.out += self.biases
        return self.out

    def parameters(self) -> list[torch.Tensor]:
        return [self.weights] + ([] if self.biases is None else [self.biases])


class BatchNorm(Layer):
    def __init__(self, dim: int, eps: float = 1e-5, momentum=0.1) -> None:
        super().__init__()

        self.eps = eps
        self.momentum = momentum

        self.gamma = torch.ones(dim)
        self.beta = torch.zeros(dim)

        self.running_mean = torch.zeros(dim)
        self.running_var = torch.ones(dim)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        if self.training:
            xmean = x.mean(0, keepdim=True)
            xvar = x.var(0, keepdim=True)
        else:
            xmean = self.running_mean
            xvar = self.running_var

        xhat = (x - xmean) / torch.sqrt(xvar + self.eps)
        self.out = self.gamma * xhat + self.beta

        if self.training:
            # Keep running average of mean and var so it can be used
            # when computing loss over whole datasets
            with torch.no_grad():
                self.running_mean = (
                    1 - self.momentum
                ) * self.running_mean + self.momentum * xmean
                self.running_var = (
                    1 - self.momentum
                ) * self.running_var + self.momentum * xvar

        return self.out

    def parameters(self) -> list[torch.Tensor]:
        return [self.gamma, self.beta]


class Tanh(Layer):
    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        self.out = torch.tanh(x)

        return self.out

    def parameters(self):
        return []
