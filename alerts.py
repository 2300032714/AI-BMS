# alerts.py
import smtplib
import ssl
import os
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from datetime import datetime


# ── Email config (set via environment variables or direct assignment) ──────────
# To use email alerts, set these in your environment OR fill in directly below.
# NEVER hardcode real passwords in production code.
EMAIL_SENDER   = os.environ.get("BMS_EMAIL_SENDER",   "")   # your Gmail
EMAIL_PASSWORD = os.environ.get("BMS_EMAIL_PASSWORD", "")   # Gmail App Password
EMAIL_RECEIVER = os.environ.get("BMS_EMAIL_RECEIVER", "")   # alert recipient

SMTP_HOST = "smtp.gmail.com"
SMTP_PORT = 587   # TLS port — works on more networks than 465

# ── Alert cooldown tracking (avoid spam) ─────────────────────────────────────
_last_alert_time = {}
COOLDOWN_SECONDS = 120   # minimum gap between same-type alerts


def _is_on_cooldown(alert_key: str) -> bool:
    now = datetime.now().timestamp()
    last = _last_alert_time.get(alert_key, 0)
    return (now - last) < COOLDOWN_SECONDS


def _mark_sent(alert_key: str):
    _last_alert_time[alert_key] = datetime.now().timestamp()


def send_email_alert(subject: str, body: str,
                     sender: str = EMAIL_SENDER,
                     password: str = EMAIL_PASSWORD,
                     receiver: str = EMAIL_RECEIVER) -> tuple:
    """
    Send an HTML email alert.
    Returns (success: bool, message: str)
    """
    if not all([sender, password, receiver]):
        return (False, "Email not configured — set BMS_EMAIL_SENDER, BMS_EMAIL_PASSWORD, BMS_EMAIL_RECEIVER")

    alert_key = subject[:40]
    if _is_on_cooldown(alert_key):
        return (False, f"Alert on cooldown ({COOLDOWN_SECONDS}s between alerts)")

    try:
        msg = MIMEMultipart("alternative")
        msg["Subject"] = f"🚨 BMS ALERT — {subject}"
        msg["From"]    = sender
        msg["To"]      = receiver

        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        html = f"""
        <html><body style="font-family:Arial,sans-serif;background:#f8fafc;padding:20px;">
          <div style="max-width:520px;margin:auto;background:#fff;border-radius:12px;
                      border-left:5px solid #dc2626;box-shadow:0 4px 12px rgba(0,0,0,0.08);overflow:hidden;">
            <div style="background:#dc2626;padding:1rem 1.5rem;">
              <h2 style="color:#fff;margin:0;font-size:1.1rem;">🚨 AI-BMS Critical Alert</h2>
              <p style="color:rgba(255,255,255,0.8);margin:0.2rem 0 0;font-size:0.8rem;">{timestamp}</p>
            </div>
            <div style="padding:1.5rem;">
              <h3 style="color:#dc2626;margin:0 0 1rem;">{subject}</h3>
              <pre style="background:#fef2f2;border:1px solid #fecaca;border-radius:8px;
                          padding:1rem;font-size:0.85rem;color:#7f1d1d;white-space:pre-wrap;">{body}</pre>
              <p style="color:#64748b;font-size:0.75rem;margin-top:1rem;">
                Sent by AI Battery Management System v2.1<br>
                Take immediate action to prevent battery damage.
              </p>
            </div>
          </div>
        </body></html>
        """
        msg.attach(MIMEText(html, "html"))

        context = ssl.create_default_context()
        with smtplib.SMTP(SMTP_HOST, SMTP_PORT) as server:
            server.ehlo()
            server.starttls(context=context)
            server.ehlo()
            server.login(sender, password)
            server.sendmail(sender, receiver, msg.as_string())

        _mark_sent(alert_key)
        return (True, f"Alert sent to {receiver}")

    except smtplib.SMTPAuthenticationError:
        return (False, "Email auth failed — check Gmail App Password")
    except smtplib.SMTPException as e:
        return (False, f"SMTP error: {e}")
    except Exception as e:
        return (False, f"Failed to send: {e}")


def build_alert_body(voltage: float, current: float, temperature: float,
                     soc: float, soh: float, faults: list, severity: str) -> str:
    """Build a plain-text alert body with all current readings."""
    fault_text = "\n".join(f"  • {f}" for f in faults) if faults else "  None"
    return f"""SEVERITY : {severity}
TIMESTAMP: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

SENSOR READINGS
  Voltage     : {voltage:.3f} V
  Current     : {current:+.3f} A
  Temperature : {temperature:.1f} °C

PREDICTIONS
  State of Charge (SoC) : {soc:.1f} %
  State of Health (SoH) : {soh:.1f} %

ACTIVE FAULTS
{fault_text}

ACTION REQUIRED: Check battery immediately and take corrective action.
"""


# ── Browser sound alert (JS injected via Streamlit) ──────────────────────────
SOUND_CRITICAL_JS = """
<script>
(function() {
  const AudioContext = window.AudioContext || window.webkitAudioContext;
  if (!AudioContext) return;
  const ctx = new AudioContext();

  function beep(freq, start, duration, vol) {
    const osc  = ctx.createOscillator();
    const gain = ctx.createGain();
    osc.connect(gain);
    gain.connect(ctx.destination);
    osc.frequency.value = freq;
    osc.type = 'square';
    gain.gain.setValueAtTime(vol, ctx.currentTime + start);
    gain.gain.exponentialRampToValueAtTime(0.001, ctx.currentTime + start + duration);
    osc.start(ctx.currentTime + start);
    osc.stop(ctx.currentTime + start + duration + 0.05);
  }

  // Urgent 3-beep pattern
  beep(880, 0.0,  0.15, 0.3);
  beep(880, 0.2,  0.15, 0.3);
  beep(880, 0.4,  0.25, 0.3);
})();
</script>
"""

SOUND_WARNING_JS = """
<script>
(function() {
  const AudioContext = window.AudioContext || window.webkitAudioContext;
  if (!AudioContext) return;
  const ctx = new AudioContext();
  const osc  = ctx.createOscillator();
  const gain = ctx.createGain();
  osc.connect(gain);
  gain.connect(ctx.destination);
  osc.frequency.value = 520;
  osc.type = 'sine';
  gain.gain.setValueAtTime(0.2, ctx.currentTime);
  gain.gain.exponentialRampToValueAtTime(0.001, ctx.currentTime + 0.4);
  osc.start(ctx.currentTime);
  osc.stop(ctx.currentTime + 0.45);
})();
</script>
"""