"""Estado puro do critério de parada antecipada."""


class EarlyStopping:
    def __init__(self, best_loss: float = float("inf"), best_epoch: int | None = None,
                 epochs_without_improvement: int = 0) -> None:
        self.best_loss = best_loss
        self.best_epoch = best_epoch
        self.epochs_without_improvement = epochs_without_improvement

    def update(self, loss: float, epoch: int) -> bool:
        if loss < self.best_loss:
            self.best_loss = loss
            self.best_epoch = epoch
            self.epochs_without_improvement = 0
            return True
        self.epochs_without_improvement += 1
        return False

    def should_stop(self, patience: int) -> bool:
        return self.epochs_without_improvement >= patience
