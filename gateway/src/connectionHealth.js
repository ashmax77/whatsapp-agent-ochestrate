const DEFAULT_ALERT_MS = 5 * 60 * 1000

let connected = false
let downSince = Date.now()
let alertLogged = false
let monitor = null

function alertAfterMs() {
  const configured = Number(process.env.WHATSAPP_DOWN_ALERT_MS)
  return Number.isFinite(configured) && configured > 0 ? configured : DEFAULT_ALERT_MS
}

export function setWhatsAppConnected(next, now = Date.now()) {
  const value = Boolean(next)
  if (value === connected) return connected
  connected = value
  if (connected) {
    downSince = null
    alertLogged = false
  } else {
    downSince = now
  }
  return connected
}

export function connectionSnapshot(now = Date.now(), thresholdMs = alertAfterMs()) {
  const downForMs = connected || downSince == null ? 0 : Math.max(0, now - downSince)
  return {
    status: 'ok',
    whatsappConnected: connected,
    downForMs,
    alert: !connected && downForMs > thresholdMs,
  }
}

export function maybeAlert(logger, now = Date.now()) {
  const snapshot = connectionSnapshot(now)
  if (snapshot.alert && !alertLogged) {
    alertLogged = true
    const message = 'WhatsApp connection has been down for more than 5 minutes'
    if (logger?.error) logger.error({ downForMs: snapshot.downForMs }, message)
    else console.error(message)
  }
  return snapshot
}

export function startConnectionMonitor(logger, intervalMs = 30000) {
  if (monitor) return monitor
  monitor = setInterval(() => maybeAlert(logger), intervalMs)
  if (typeof monitor.unref === 'function') monitor.unref()
  return monitor
}

export function stopConnectionMonitor() {
  if (monitor) clearInterval(monitor)
  monitor = null
}

export function resetConnectionHealthForTests() {
  connected = false
  downSince = Date.now()
  alertLogged = false
  stopConnectionMonitor()
}
