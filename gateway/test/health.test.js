import assert from 'node:assert/strict'
import { afterEach, test } from 'node:test'
import {
  connectionSnapshot,
  maybeAlert,
  resetConnectionHealthForTests,
  setWhatsAppConnected,
} from '../src/connectionHealth.js'
import { assertInternalSecret, resolveInternalSecret } from '../src/internalSecret.js'

afterEach(() => {
  resetConnectionHealthForTests()
})

test('health stays disconnected until WhatsApp reports an open connection', () => {
  setWhatsAppConnected(false)
  assert.equal(connectionSnapshot().whatsappConnected, false)

  setWhatsAppConnected(true)
  const connected = connectionSnapshot()
  assert.equal(connected.whatsappConnected, true)
  assert.equal(connected.alert, false)
  assert.equal(connected.downForMs, 0)
})

test('alerts only after WhatsApp has been down for more than 5 minutes', () => {
  const started = 1_700_000_000_000
  setWhatsAppConnected(true)
  setWhatsAppConnected(false, started)
  const early = connectionSnapshot(started + 5 * 60 * 1000)
  assert.equal(early.whatsappConnected, false)
  assert.equal(early.alert, false)

  const late = maybeAlert(null, started + 5 * 60 * 1000 + 1)
  assert.equal(late.alert, true)
})

test('local development may use the default internal secret', () => {
  assert.equal(resolveInternalSecret('', 'development'), 'pizza-internal-dev-secret')
  assert.equal(assertInternalSecret('pizza-internal-dev-secret', 'test'), 'pizza-internal-dev-secret')
})

test('production refuses the default internal secret', () => {
  assert.throws(
    () => assertInternalSecret('pizza-internal-dev-secret', 'production'),
    /unique value/
  )
  assert.throws(() => resolveInternalSecret('', 'production'), /must be set/)
  assert.equal(assertInternalSecret('unique-production-secret', 'production'), 'unique-production-secret')
})
