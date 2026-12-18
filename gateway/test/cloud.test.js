import assert from 'node:assert/strict'
import crypto from 'node:crypto'
import http from 'node:http'
import { after, before, test } from 'node:test'
import { createCloudGateway } from '../src/cloud.js'

const APP_SECRET = 'test-app-secret'
const INTERNAL_SECRET = 'test-internal-secret'

function sign(body) {
  return 'sha256=' + crypto.createHmac('sha256', APP_SECRET).update(body).digest('hex')
}

function listen(server) {
  return new Promise((resolve) => {
    server.listen(0, '127.0.0.1', () => resolve(server.address().port))
  })
}

function request(port, { method, path, headers = {}, body }) {
  return new Promise((resolve, reject) => {
    const req = http.request(
      { hostname: '127.0.0.1', port, method, path, headers },
      (res) => {
        const chunks = []
        res.on('data', (chunk) => chunks.push(chunk))
        res.on('end', () => {
          resolve({
            status: res.statusCode,
            body: Buffer.concat(chunks).toString('utf8'),
          })
        })
      }
    )
    req.on('error', reject)
    if (body) req.write(body)
    req.end()
  })
}

const brainCalls = []
const graphCalls = []

const brain = http.createServer(async (req, res) => {
  const chunks = []
  for await (const chunk of req) chunks.push(chunk)
  const payload = JSON.parse(Buffer.concat(chunks).toString('utf8') || '{}')
  brainCalls.push(payload)
  res.writeHead(200, { 'Content-Type': 'application/json' })
  res.end(JSON.stringify({ reply_text: 'Your order is confirmed', meta: { stage: 'placed' } }))
})

const graph = http.createServer(async (req, res) => {
  const chunks = []
  for await (const chunk of req) chunks.push(chunk)
  graphCalls.push({
    method: req.method,
    url: req.url,
    auth: req.headers.authorization,
    body: Buffer.concat(chunks).toString('utf8'),
  })
  res.writeHead(200, { 'Content-Type': 'application/json' })
  res.end(JSON.stringify({ messages: [{ id: 'wamid.OUT' }], url: 'http://127.0.0.1/unused' }))
})

let brainPort
let graphPort
let gateway
let webhookPort
let internalPort

before(async () => {
  brainPort = await listen(brain)
  graphPort = await listen(graph)
  gateway = createCloudGateway({
    brainUrl: `http://127.0.0.1:${brainPort}`,
    graphBaseUrl: `http://127.0.0.1:${graphPort}`,
    verifyToken: 'verify-me',
    appSecret: APP_SECRET,
    accessToken: 'graph-token',
    phoneNumberId: '12345',
    internalSecret: INTERNAL_SECRET,
    webhookPort: 0,
    internalPort: 0,
    host: '127.0.0.1',
  })
  const ports = await gateway.start()
  webhookPort = ports.webhookPort
  internalPort = ports.internalPort
})

after(async () => {
  await gateway.stop()
  brain.close()
  graph.close()
})

test('reports the real Cloud API connection state', async () => {
  const health = await request(internalPort, { method: 'GET', path: '/health' })
  assert.equal(health.status, 200)
  const body = JSON.parse(health.body)
  assert.equal(body.whatsappConnected, true)
  assert.equal(body.alert, false)
  assert.equal(body.gateway, 'cloud')
})

test('verifies the Meta webhook challenge', async () => {
  const ok = await request(webhookPort, {
    method: 'GET',
    path: '/webhook?hub.mode=subscribe&hub.verify_token=verify-me&hub.challenge=abc123',
  })
  assert.equal(ok.status, 200)
  assert.equal(ok.body, 'abc123')

  const denied = await request(webhookPort, {
    method: 'GET',
    path: '/webhook?hub.mode=subscribe&hub.verify_token=wrong&hub.challenge=abc123',
  })
  assert.equal(denied.status, 403)
})

test('rejects webhook posts with an invalid signature', async () => {
  const body = JSON.stringify({ entry: [] })
  const res = await request(webhookPort, {
    method: 'POST',
    path: '/webhook',
    headers: {
      'Content-Type': 'application/json',
      'X-Hub-Signature-256': 'sha256=' + '00'.repeat(32),
      'Content-Length': Buffer.byteLength(body),
    },
    body,
  })
  assert.equal(res.status, 401)
})

test('forwards a signed text webhook to the brain /message contract', async () => {
  brainCalls.length = 0
  graphCalls.length = 0
  const payload = {
    entry: [
      {
        changes: [
          {
            value: {
              contacts: [{ profile: { name: 'Kasun' } }],
              messages: [
                {
                  from: '94771234567',
                  id: 'wamid.IN1',
                  timestamp: '1731100000',
                  type: 'text',
                  text: { body: 'I want one medium Supreme' },
                },
              ],
            },
          },
        ],
      },
    ],
  }
  const body = JSON.stringify(payload)
  const res = await request(webhookPort, {
    method: 'POST',
    path: '/webhook',
    headers: {
      'Content-Type': 'application/json',
      'X-Hub-Signature-256': sign(body),
      'Content-Length': Buffer.byteLength(body),
    },
    body,
  })
  assert.equal(res.status, 200)

  const deadline = Date.now() + 2000
  while ((brainCalls.length === 0 || graphCalls.length === 0) && Date.now() < deadline) {
    await new Promise((resolve) => setTimeout(resolve, 25))
  }
  assert.equal(brainCalls.length, 1)
  assert.deepEqual(brainCalls[0], {
    user_id: '94771234567',
    type: 'text',
    content: 'I want one medium Supreme',
    message_id: 'wamid.IN1',
    push_name: 'Kasun',
    location: null,
    audio_b64: null,
    audio_mime: null,
    timestamp: 1731100000,
  })
  assert.equal(graphCalls.length, 1)
  assert.equal(graphCalls[0].url, '/v21.0/12345/messages')
  const sent = JSON.parse(graphCalls[0].body)
  assert.equal(sent.to, '94771234567')
  assert.equal(sent.text.body, 'Your order is confirmed')
})

test('internal /send keeps the brain notifier contract', async () => {
  graphCalls.length = 0
  const denied = await request(internalPort, {
    method: 'POST',
    path: '/send',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ jid: '94770000001', text: 'New order' }),
  })
  assert.equal(denied.status, 401)

  const ok = await request(internalPort, {
    method: 'POST',
    path: '/send',
    headers: {
      'Content-Type': 'application/json',
      'X-Internal-Secret': INTERNAL_SECRET,
    },
    body: JSON.stringify({ jid: '94770000001@s.whatsapp.net', text: 'New order' }),
  })
  assert.equal(ok.status, 200)
  assert.equal(JSON.parse(ok.body).ok, true)
  assert.equal(graphCalls.length, 1)
  assert.equal(JSON.parse(graphCalls[0].body).to, '94770000001')
})
