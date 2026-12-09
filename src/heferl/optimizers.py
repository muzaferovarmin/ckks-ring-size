"""Shared trusted-coordinator optimizers; no Ray or crypto imports."""
import math
import numpy as np

class AdamState:
    """Plaintext ADAM moment estimates for all weights + bias.

    Lives on the server across rounds. Never encrypted.
    """

    def __init__(self, n_features,
                 lr=1e-3, beta1=0.9, beta2=0.999, eps=1e-8):
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps

        # First & second moment for each weight
        self.m_w = np.zeros(n_features)
        self.v_w = np.zeros(n_features)
        # First & second moment for bias
        self.m_b = 0.0
        self.v_b = 0.0

        self.t = 0  # timestep (for bias correction)

    def step(self, w_vals, b_val, grad_w, grad_b):
        """Apply one ADAM update.

        Parameters
        ----------
        w_vals : list[float]   current weight values
        b_val  : float         current bias
        grad_w : list[float]   averaged gradient per weight
        grad_b : float         averaged gradient for bias

        Returns
        -------
        w_new_vals : list[float]
        b_new_val  : float
        """
        self.t += 1
        b1, b2, eps, lr = self.beta1, self.beta2, self.eps, self.lr

        gw = np.asarray(grad_w, dtype=float)
        w = np.asarray(w_vals, dtype=float)

        # ----- Weights -----
        self.m_w = b1 * self.m_w + (1 - b1) * gw
        self.v_w = b2 * self.v_w + (1 - b2) * (gw ** 2)

        m_hat_w = self.m_w / (1 - b1 ** self.t)
        v_hat_w = self.v_w / (1 - b2 ** self.t)

        w_new = w - lr * m_hat_w / (np.sqrt(v_hat_w) + eps)

        # ----- Bias -----
        self.m_b = b1 * self.m_b + (1 - b1) * grad_b
        self.v_b = b2 * self.v_b + (1 - b2) * (grad_b ** 2)

        m_hat_b = self.m_b / (1 - b1 ** self.t)
        v_hat_b = self.v_b / (1 - b2 ** self.t)

        b_new = b_val - lr * m_hat_b / (math.sqrt(v_hat_b) + eps)

        return list(w_new), float(b_new)


class OptimizerState:
    """State for full-batch GD, momentum, Nesterov, AdaGrad, and RMSProp.

    Nesterov requires gradients evaluated at evaluation_point(), while step()
    always receives the original model. State persists across pruning events.
    """
    def __init__(self, n_features, name, lr, momentum=0.9, decay=0.9, eps=1e-8):
        self.name, self.lr = name, lr
        self.momentum, self.decay, self.eps = momentum, decay, eps
        self.velocity = np.zeros(n_features + 1)
        self.second = np.zeros(n_features + 1)

    def evaluation_point(self, weights, bias):
        params = np.r_[weights, bias]
        if self.name == "nesterov":
            params -= self.lr * self.momentum * self.velocity
        return params[:-1].tolist(), float(params[-1])

    def step(self, weights, bias, grad_w, grad_b):
        params = np.r_[weights, bias]
        gradient = np.r_[grad_w, grad_b]
        if self.name == "gd":
            update = gradient
        elif self.name in ("momentum", "nesterov"):
            self.velocity = self.momentum * self.velocity + gradient
            update = self.velocity
        elif self.name in ("adagrad", "rmsprop"):
            if self.name == "adagrad":
                self.second += gradient ** 2
            else:
                self.second = self.decay * self.second + (1 - self.decay) * gradient ** 2
            update = gradient / (np.sqrt(self.second) + self.eps)
        else:
            raise ValueError(f"Unknown optimizer: {self.name}")
        params -= self.lr * update
        return params[:-1].tolist(), float(params[-1])


def make_optimizer(cfg, n_features, name=None):
    name = name or cfg.optimizer
    lr = cfg.optimizer_lr
    if lr is None:
        lr = cfg.adam_lr if name == "adam" else cfg.lr
    if name == "adam":
        return AdamState(n_features, lr, cfg.adam_beta1, cfg.adam_beta2, cfg.adam_eps)
    return OptimizerState(n_features, name, lr, cfg.momentum, cfg.rmsprop_decay, cfg.adam_eps)
