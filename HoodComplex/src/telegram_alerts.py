"""Telegram alerts integration for HoodComplex.

Sends trade signals, drift alerts, regime pauses, and session summaries
to a Telegram chat via the Bot API.

Setup:
1. Create a bot via @BotFather on Telegram — get your BOT_TOKEN
2. Start a chat with your bot and send /start
3. Get your CHAT_ID (use getUpdates or @userinfobot)
4. Add to .env:
   TELEGRAM_BOT_TOKEN=your_bot_token
   TELEGRAM_CHAT_ID=your_chat_id
"""

from __future__ import annotations

import os
from typing import Optional

import requests


class TelegramAlerter:
    """Sends formatted alerts to a Telegram chat."""

    def __init__(
        self,
        bot_token: Optional[str] = None,
        chat_id: Optional[str] = None,
        enabled: bool = True,
    ):
        self.bot_token = bot_token or os.getenv("TELEGRAM_BOT_TOKEN", "")
        self.chat_id = chat_id or os.getenv("TELEGRAM_CHAT_ID", "")
        self.enabled = enabled and bool(self.bot_token) and bool(self.chat_id)
        self.base_url = f"https://api.telegram.org/bot{self.bot_token}" if self.bot_token else ""
        self.session = requests.Session()

    def _send(self, text: str, parse_mode: str = "HTML") -> bool:
        """Send a message to the Telegram chat."""
        if not self.enabled:
            return False

        url = f"{self.base_url}/sendMessage"
        payload = {
            "chat_id": self.chat_id,
            "text": text,
            "parse_mode": parse_mode,
            "disable_web_page_preview": True,
        }

        try:
            resp = self.session.post(url, json=payload, timeout=10)
            resp.raise_for_status()
            return True
        except Exception as e:
            print(f"Telegram alert failed: {e}")
            return False

    # ------------------------------------------------------------------
    # Trade signal alert
    # ------------------------------------------------------------------
    def send_trade_signal(
        self,
        instrument: str,
        direction: str,
        entry_price: float,
        stop_loss: float,
        take_profit: float,
        confidence: float,
        risk_reward: float,
        position_size: float,
        risk_amount: float,
        atr: float,
        timestamp: str,
    ) -> bool:
        """Send a trade signal alert."""
        direction_emoji = "🟢" if direction == "LONG" else "🔴"
        text = (
            f"{direction_emoji} <b>Trade Signal</b>\n"
            f"<b>Instrument:</b> {instrument}\n"
            f"<b>Direction:</b> {direction}\n"
            f"<b>Entry:</b> {entry_price:.5f}\n"
            f"<b>Stop Loss:</b> {stop_loss:.5f}\n"
            f"<b>Take Profit:</b> {take_profit:.5f}\n"
            f"<b>Confidence:</b> {confidence:.2%}\n"
            f"<b>Risk:Reward:</b> 1:{risk_reward:.2f}\n"
            f"<b>Position Size:</b> {position_size:.2f}\n"
            f"<b>Risk Amount:</b> ${risk_amount:.2f}\n"
            f"<b>ATR:</b> {atr:.5f}\n"
            f"<b>Time:</b> {timestamp}"
        )
        return self._send(text)

    # ------------------------------------------------------------------
    # Trade executed alert
    # ------------------------------------------------------------------
    def send_trade_executed(
        self,
        trade_id: str,
        instrument: str,
        direction: str,
        entry_price: float,
        position_size: float,
        confidence: float,
    ) -> bool:
        """Send a trade execution confirmation."""
        direction_emoji = "🟢" if direction == "LONG" else "🔴"
        text = (
            f"✅ <b>Trade Executed</b>\n"
            f"<b>ID:</b> {trade_id}\n"
            f"<b>Instrument:</b> {instrument}\n"
            f"<b>Direction:</b> {direction_emoji} {direction}\n"
            f"<b>Entry:</b> {entry_price:.5f}\n"
            f"<b>Size:</b> {position_size:.2f}\n"
            f"<b>Confidence:</b> {confidence:.2%}"
        )
        return self._send(text)

    # ------------------------------------------------------------------
    # Trade closed alert
    # ------------------------------------------------------------------
    def send_trade_closed(
        self,
        trade_id: str,
        instrument: str,
        direction: str,
        entry_price: float,
        exit_price: float,
        pnl: float,
        pnl_pct: float,
        exit_reason: str,
    ) -> bool:
        """Send a trade closure alert."""
        pnl_emoji = "💰" if pnl > 0 else "📉"
        direction_emoji = "🟢" if direction == "LONG" else "🔴"
        text = (
            f"{pnl_emoji} <b>Trade Closed</b>\n"
            f"<b>ID:</b> {trade_id}\n"
            f"<b>Instrument:</b> {instrument}\n"
            f"<b>Direction:</b> {direction_emoji} {direction}\n"
            f"<b>Entry:</b> {entry_price:.5f}\n"
            f"<b>Exit:</b> {exit_price:.5f}\n"
            f"<b>P&L:</b> ${pnl:.2f} ({pnl_pct:.2f}%)\n"
            f"<b>Reason:</b> {exit_reason}"
        )
        return self._send(text)

    # ------------------------------------------------------------------
    # Drift/regime alert
    # ------------------------------------------------------------------
    def send_drift_alert(
        self,
        instrument: str,
        drift_type: str,
        metric: str,
        current_value: float,
        reference_value: float,
        drift_score: float,
        recommendation: str,
        action: str = "none",
    ) -> bool:
        """Send a drift monitoring alert."""
        emoji = "🚨" if action in ("trading_paused",) else "⚠️"
        text = (
            f"{emoji} <b>Drift Alert</b>\n"
            f"<b>Instrument:</b> {instrument}\n"
            f"<b>Type:</b> {drift_type}\n"
            f"<b>Metric:</b> {metric}\n"
            f"<b>Current:</b> {current_value:.4f}\n"
            f"<b>Reference:</b> {reference_value:.4f}\n"
            f"<b>Drift Score:</b> {drift_score:.3f}\n"
            f"<b>Action:</b> {action}\n"
            f"<b>{recommendation}</b>"
        )
        return self._send(text)

    # ------------------------------------------------------------------
    # Regime pause/resume
    # ------------------------------------------------------------------
    def send_regime_pause(
        self,
        instrument: str,
        reason: str,
    ) -> bool:
        """Send a trading pause alert."""
        text = (
            f"⏸️ <b>Trading Paused</b>\n"
            f"<b>Instrument:</b> {instrument}\n"
            f"<b>Reason:</b> {reason}\n"
            f"<b>Action:</b> No new trades will be opened until regime stabilizes."
        )
        return self._send(text)

    def send_regime_resume(
        self,
        instrument: str,
    ) -> bool:
        """Send a trading resume alert."""
        text = (
            f"▶️ <b>Trading Resumed</b>\n"
            f"<b>Instrument:</b> {instrument}\n"
            f"<b>Reason:</b> Regime stabilized — volatility returned to normal."
        )
        return self._send(text)

    # ------------------------------------------------------------------
    # Session summary
    # ------------------------------------------------------------------
    def send_session_summary(
        self,
        session_id: str,
        instrument: str,
        timeframe: str,
        initial_balance: float,
        current_balance: float,
        total_pnl: float,
        total_pct: float,
        total_trades: int,
        win_rate: float,
        expectancy: float,
        max_drawdown_pct: float,
        sharpe_ratio: float,
        profit_factor: float,
        open_positions: int,
        drift_alerts: int,
        regime_pauses: int,
        trades_per_day: float,
    ) -> bool:
        """Send a session summary alert."""
        pnl_emoji = "📈" if total_pnl >= 0 else "📉"
        text = (
            f"{pnl_emoji} <b>Session Summary</b>\n"
            f"<b>ID:</b> {session_id}\n"
            f"<b>Instrument:</b> {instrument} ({timeframe})\n"
            f"<b>Balance:</b> ${initial_balance:,.2f} → ${current_balance:,.2f}\n"
            f"<b>P&L:</b> ${total_pnl:,.2f} ({total_pct:.2f}%)\n"
            f"<b>Trades:</b> {total_trades} | Win Rate: {win_rate:.2%}\n"
            f"<b>Expectancy:</b> ${expectancy:.2f}/trade\n"
            f"<b>Max DD:</b> {max_drawdown_pct:.2f}% | Sharpe: {sharpe_ratio:.2f}\n"
            f"<b>Profit Factor:</b> {profit_factor:.2f}\n"
            f"<b>Open:</b> {open_positions} | Drift Alerts: {drift_alerts}\n"
            f"<b>Regime Pauses:</b> {regime_pauses} | Trades/Day: {trades_per_day:.1f}"
        )
        return self._send(text)

    # ------------------------------------------------------------------
    # System status
    # ------------------------------------------------------------------
    def send_system_status(
        self,
        status: str,
        message: str,
    ) -> bool:
        """Send a system status alert (startup, shutdown, error)."""
        emoji = "🟢" if status == "started" else "🔴" if status == "error" else "🟡"
        text = (
            f"{emoji} <b>System {status.title()}</b>\n"
            f"<b>{message}</b>"
        )
        return self._send(text)

    def test_connection(self) -> bool:
        """Test the Telegram connection by sending a test message."""
        if not self.enabled:
            print("Telegram alerts not enabled — check TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID")
            return False
        return self._send("✅ <b>HoodComplex Telegram alerts connected!</b>")


def send_trade_signal_alert(
    alerter: TelegramAlerter,
    instrument: str,
    direction: str,
    entry_price: float,
    stop_loss: float,
    take_profit: float,
    confidence: float,
    risk_reward: float,
    position_size: float,
    risk_amount: float,
    atr: float,
    timestamp: str,
) -> bool:
    """Convenience function to send a trade signal alert."""
    return alerter.send_trade_signal(
        instrument=instrument,
        direction=direction,
        entry_price=entry_price,
        stop_loss=stop_loss,
        take_profit=take_profit,
        confidence=confidence,
        risk_reward=risk_reward,
        position_size=position_size,
        risk_amount=risk_amount,
        atr=atr,
        timestamp=timestamp,
    )


if __name__ == "__main__":
    # Test with environment variables
    alerter = TelegramAlerter()
    if alerter.enabled:
        alerter.test_connection()
    else:
        print("Set TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID to test")