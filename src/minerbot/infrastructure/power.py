"""Ações de energia do sistema operacional."""
import subprocess


class SystemPowerManager:
    def shutdown(self) -> None:
        subprocess.run(["shutdown", "/s", "/t", "0"], check=True)
