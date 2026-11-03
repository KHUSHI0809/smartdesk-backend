"""
Email notifications over SMTP.

Sending happens on a background thread so a slow or unreachable mail server
never stalls the inference loop. Failures are logged and recorded against the
alert row rather than raised.
"""

from __future__ import annotations

import logging
import smtplib
import threading
from email.message import EmailMessage
from typing import Callable, Optional

logger = logging.getLogger(__name__)


class EmailNotifier:
    def __init__(
        self,
        host: str,
        port: int,
        user: str,
        password: str,
        sender: str,
        recipient: str,
        enabled: bool = False,
    ) -> None:
        self.host = host
        self.port = port
        self.user = user
        self.password = password
        self.sender = sender or user
        self.recipient = recipient
        self.enabled = enabled
        self.last_error: Optional[str] = None

    @property
    def configured(self) -> bool:
        return bool(self.host and self.user and self.password and self.recipient)

    def send_async(
        self,
        subject: str,
        body: str,
        on_success: Optional[Callable[[], None]] = None,
    ) -> None:
        """Queue an email without blocking the caller."""
        if not self.enabled:
            logger.debug("Email disabled, skipping: %s", subject)
            return
        if not self.configured:
            self.last_error = "SMTP is not fully configured (host/user/password/recipient)."
            logger.warning(self.last_error)
            return

        thread = threading.Thread(
            target=self._send,
            args=(subject, body, on_success),
            daemon=True,
            name="smartdesk-email",
        )
        thread.start()

    def send_sync(self, subject: str, body: str) -> bool:
        """Send and wait. Used by the /notifications/test endpoint."""
        return self._send(subject, body, None)

    def _send(
        self,
        subject: str,
        body: str,
        on_success: Optional[Callable[[], None]],
    ) -> bool:
        message = EmailMessage()
        message["Subject"] = subject
        message["From"] = self.sender
        message["To"] = self.recipient
        message.set_content(body)

        try:
            with smtplib.SMTP(self.host, self.port, timeout=15) as server:
                server.starttls()
                server.login(self.user, self.password)
                server.send_message(message)
            self.last_error = None
            logger.info("Sent alert email: %s", subject)
            if on_success is not None:
                on_success()
            return True
        except Exception as exc:  # noqa: BLE001 - never let email break detection
            self.last_error = str(exc)
            logger.error("Email send failed: %s", exc)
            return False
