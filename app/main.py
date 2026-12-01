"""Application entry point for Privacy-First Offline PII Redaction Studio."""

from __future__ import annotations

import sys

from app.config import enforce_offline_env, ensure_runtime_dirs


def main() -> int:
    """Enforce offline runtime environment and launch the PySide6 desktop app."""
    enforce_offline_env()
    ensure_runtime_dirs()

    from PySide6.QtWidgets import QApplication
    from app.ui.main_window import MainWindow

    app = QApplication(sys.argv)
    app.setApplicationName("Privacy-First Offline PII Redaction Studio")
    window = MainWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
