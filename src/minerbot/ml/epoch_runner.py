"""Orquestra épocas, checkpoints e atualização do estado do treino."""
import time


class EpochRunner:
    def __init__(self, checkpoint_manager, model_repository, workspace, train_epoch, validate_epoch):
        self.checkpoint_manager = checkpoint_manager
        self.model_repository = model_repository
        self.workspace = workspace
        self.train_epoch = train_epoch
        self.validate_epoch = validate_epoch

    def run(self, state, cfg, training_data, training_model, on_epoch_end):
        model, optimizer = training_model.model, training_model.optimizer
        stopping = training_model.stopping
        best_path = self.workspace.best_model_path(state.name)
        last_path = self.workspace.last_checkpoint_path(state.name)
        for epoch in range(training_model.start_epoch, cfg.epochs):
            started = time.perf_counter()
            train_loss = self.train_epoch(model, training_data.train_loader, optimizer,
                training_model.scaler, training_data.key_criterion,
                training_data.mouse_x_criterion, training_data.mouse_y_criterion,
                cfg, training_model.amp_enabled)
            val_loss = self.validate_epoch(model, training_data.validation_loader,
                training_data.key_criterion, training_data.mouse_x_criterion,
                training_data.mouse_y_criterion, cfg, training_model.amp_enabled)
            training_model.scheduler.step()
            improved = stopping.update(val_loss, epoch + 1)
            if improved:
                state.best_epoch = epoch + 1
                self.checkpoint_manager.save(best_path, {
                    "model_state_dict": model.state_dict(), "config": cfg.model_dump(),
                    "epoch": epoch + 1, "best_val_loss": stopping.best_loss,
                    "best_epoch": epoch + 1})
            self.checkpoint_manager.save(last_path, {
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": training_model.scheduler.state_dict(),
                "scaler_state_dict": training_model.scaler.state_dict(),
                "epoch": epoch + 1, "best_val_loss": stopping.best_loss,
                "best_epoch": state.best_epoch or (epoch + 1),
                "epochs_without_improvement": stopping.epochs_without_improvement,
                "config": cfg.model_dump()})
            duration = time.perf_counter() - started
            state.current_epoch = epoch + 1
            state.last_train_loss = float(train_loss)
            state.last_val_loss = float(val_loss)
            state.best_val_loss = float(stopping.best_loss)
            state.epochs_without_improvement = stopping.epochs_without_improvement
            state.training_duration_seconds += duration
            state.epoch_history.append({"epoch": epoch + 1,
                "train_loss": float(train_loss), "validation_loss": float(val_loss),
                "best_validation_loss": float(stopping.best_loss),
                "learning_rate": float(optimizer.param_groups[0]["lr"]),
                "duration_seconds": float(duration)})
            self.model_repository.save(state)
            if on_epoch_end:
                on_epoch_end(epoch + 1, cfg.epochs, train_loss, val_loss, stopping.best_loss)
            if stopping.should_stop(cfg.early_stopping_patience):
                state.stopped_early = True
                break
        return state
