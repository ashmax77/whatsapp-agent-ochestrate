/**
 * Official Meta WhatsApp Cloud API gateway.
 * Inbound webhooks are normalized onto the brain POST /message contract.
 * Brain staff notifications keep POST /send with X-Internal-Secret.
 */

import crypto from 'node:crypto'
import http from 'node:http'
import { pathToFileURL } from 'node:url'
import { config } from './config.js'
import { askBrain } from './brainClient.js'
import {
  maybeAlert,
  setWhatsAppConnected,
  startConnectionMonitor,
  stopConnectionMonitor,
} from './connectionHealth.js'
import { assertInternalSecret } from './internalSecret.js'

function splitLongReply(text, maxChars = config.maxReplyChars) {
  if (!text || text.length <= maxChars) return [text]
  const chunks = []
  let remaining = text
  while (remaining.length > maxChars) {
    let splitIdx = remaining.lastIndexOf('\n', maxChars)
    if (splitIdx <= 0) splitIdx = remaining.lastIndexOf(' ', maxChars)
    if (splitIdx <= 0) splitIdx = maxChars
    chunks.push(remaining.slice(0, splitIdx).trim())
    remaining = remaining.slice(splitIdx).trim()
  }
  if (remaining) chunks.push(remaining)
  return chunks
}

export function verifyMetaSignature(rawBody, signatureHeader, appSecret) {
  if (!appSecret || !signatureHeader || !signatureHeader.startsWith('sha256=')) {
    return false
  }
  const signature = signatureHeader.substring(7)
  const expected = crypto.createHmac('sha256', appSecret).update(rawBody).digest('hex')
  const signatureBuf = Buffer.from(signature, 'hex')
  const expectedBuf = Buffer.from(expected, 'hex')
  if (signatureBuf.length !== expectedBuf.length) return false
  return crypto.timingSafeEqual(signatureBuf, expectedBuf)
}

function readBody(req) {
  return new Promise((resolve, reject) => {
    const chunks = []
    req.on('data', (chunk) => chunks.push(chunk))
    req.on('end', () => resolve(Buffer.concat(chunks)))
    req.on('error', reject)
  })
}

function sendJson(res, statusCode, payload) {
  res.writeHead(statusCode, { 'Content-Type': 'application/json' })
  res.end(JSON.stringify(payload))
}

function recipientPhone(jidOrPhone) {
  return String(jidOrPhone || '')
    .replace('@s.whatsapp.net', '')
    .replace(/[^0-9]/g, '')
}

export function createCloudGateway(overrides = {}) {
  const options = {
    brainUrl: overrides.brainUrl ?? config.brainUrl,
    graphBaseUrl: overrides.graphBaseUrl ?? process.env.WHATSAPP_GRAPH_BASE_URL ?? 'https://graph.facebook.com',
    verifyToken: overrides.verifyToken ?? process.env.WHATSAPP_VERIFY_TOKEN ?? '',
    appSecret: overrides.appSecret ?? process.env.WHATSAPP_APP_SECRET ?? '',
    accessToken: overrides.accessToken ?? process.env.WHATSAPP_ACCESS_TOKEN ?? '',
    phoneNumberId: overrides.phoneNumberId ?? process.env.WHATSAPP_PHONE_NUMBER_ID ?? '',
    internalSecret: overrides.internalSecret ?? config.internalSecret,
    webhookPort: overrides.webhookPort ?? Number(process.env.PORT ?? 3000),
    internalPort: overrides.internalPort ?? config.internalPort,
    host: overrides.host ?? '0.0.0.0',
    maxAudioSeconds: overrides.maxAudioSeconds ?? config.maxAudioSeconds,
    maxAudioBytes: overrides.maxAudioBytes ?? config.maxAudioBytes,
    maxReplyChars: overrides.maxReplyChars ?? config.maxReplyChars,
  }

  let webhookServer = null
  let internalServer = null

  async function graphFetch(path, init = {}) {
    let response
    try {
      response = await fetch(`${options.graphBaseUrl}${path}`, {
        ...init,
        headers: {
          Authorization: `Bearer ${options.accessToken}`,
          ...(init.headers || {}),
        },
      })
    } catch (err) {
      setWhatsAppConnected(false)
      throw err
    }
    if (!response.ok) {
      const body = await response.text()
      setWhatsAppConnected(false)
      throw new Error(`Graph API ${response.status}: ${body}`)
    }
    setWhatsAppConnected(true)
    return response
  }

  async function sendGraphText(to, text) {
    await graphFetch(`/v21.0/${options.phoneNumberId}/messages`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        messaging_product: 'whatsapp',
        recipient_type: 'individual',
        to,
        type: 'text',
        text: { body: text },
      }),
    })
  }

  async function sendGraphAudio(to, audioB64, mime = 'audio/ogg') {
    const audio = Buffer.from(audioB64, 'base64')
    const form = new FormData()
    form.append('messaging_product', 'whatsapp')
    form.append('type', mime)
    form.append('file', new Blob([audio], { type: mime }), 'reply.ogg')
    const uploaded = await graphFetch(`/v21.0/${options.phoneNumberId}/media`, {
      method: 'POST',
      body: form,
    })
    const media = await uploaded.json()
    if (!media.id) throw new Error('Graph media upload did not return an id')
    await graphFetch(`/v21.0/${options.phoneNumberId}/messages`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        messaging_product: 'whatsapp',
        recipient_type: 'individual',
        to,
        type: 'audio',
        audio: { id: media.id },
      }),
    })
  }

  async function downloadAudio(audioId) {
    const metaRes = await graphFetch(`/v21.0/${audioId}`)
    const meta = await metaRes.json()
    if (!meta.url) throw new Error('Graph media metadata did not include a download URL')
    const audioRes = await fetch(meta.url, {
      headers: { Authorization: `Bearer ${options.accessToken}` },
    })
    if (!audioRes.ok) {
      setWhatsAppConnected(false)
      throw new Error(`Graph media download failed: ${audioRes.status}`)
    }
    setWhatsAppConnected(true)
    const buffer = Buffer.from(await audioRes.arrayBuffer())
    return { buffer, byteLength: buffer.length }
  }

  async function deliverReply(to, reply) {
    if (reply?.reply_text) {
      for (const part of splitLongReply(reply.reply_text, options.maxReplyChars)) {
        await sendGraphText(to, part)
      }
    }
    if (reply?.reply_audio_b64) {
      await sendGraphAudio(to, reply.reply_audio_b64, reply.reply_audio_mime || 'audio/ogg')
    }
  }

  async function normalizeMessage(message, contact) {
    const normalized = {
      user_id: message.from,
      type: message.type,
      content: null,
      message_id: message.id,
      push_name: contact?.profile?.name || 'Customer',
      location: null,
      audio_b64: null,
      audio_mime: null,
      timestamp: Number.parseInt(message.timestamp, 10),
    }

    if (message.type === 'text') {
      normalized.content = message.text?.body ?? null
      return { normalized, rejectText: null }
    }
    if (message.type === 'location') {
      normalized.type = 'location'
      normalized.location = {
        lat: message.location.latitude,
        lng: message.location.longitude,
        name: message.location.name ?? null,
        address: message.location.address ?? null,
      }
      return { normalized, rejectText: null }
    }
    if (message.type === 'audio') {
      const declaredSeconds = Number(message.audio?.seconds || 0)
      if (declaredSeconds > options.maxAudioSeconds) {
        return {
          normalized,
          rejectText: `That voice note is a bit too long (${declaredSeconds}s). Please keep voice notes under ${options.maxAudioSeconds} seconds or type your order 🙂`,
        }
      }
      const audio = await downloadAudio(message.audio.id)
      if (audio.byteLength > options.maxAudioBytes) {
        return {
          normalized,
          rejectText: 'That voice note file is too large (max 2 MB). Please send a shorter voice note or type your message 🙂',
        }
      }
      normalized.type = 'audio'
      normalized.audio_b64 = audio.buffer.toString('base64')
      normalized.audio_mime = message.audio.mime_type || 'audio/ogg'
      return { normalized, rejectText: null }
    }

    normalized.type = 'other'
    return { normalized, rejectText: null }
  }

  async function processWebhook(body) {
    const entries = body?.entry || []
    for (const entry of entries) {
      for (const change of entry.changes || []) {
        const value = change.value || {}
        const contact = value.contacts?.[0]
        for (const message of value.messages || []) {
          const to = message.from
          try {
            const { normalized, rejectText } = await normalizeMessage(message, contact)
            if (rejectText) {
              await sendGraphText(to, rejectText)
              continue
            }
            const reply = await askBrain(normalized, options.brainUrl)
            await deliverReply(to, reply)
          } catch (err) {
            console.error('[Cloud Gateway] Failed to process message from ' + to, err)
            try {
              await sendGraphText(
                to,
                'Sorry, something went wrong on our side. Please try again in a moment 🙏'
              )
            } catch (sendErr) {
              console.error('[Cloud Gateway] Failed to send fallback reply', sendErr)
            }
          }
        }
      }
    }
  }

  function handleWebhook(req, res) {
    const url = new URL(req.url, 'http://localhost')
    if (req.method === 'GET' && url.pathname === '/health') {
      return sendJson(res, 200, { ...maybeAlert(), gateway: 'cloud' })
    }
    if (req.method === 'GET' && url.pathname === '/webhook') {
      const mode = url.searchParams.get('hub.mode')
      const token = url.searchParams.get('hub.verify_token')
      const challenge = url.searchParams.get('hub.challenge')
      if (mode === 'subscribe' && token && token === options.verifyToken) {
        res.writeHead(200, { 'Content-Type': 'text/plain' })
        res.end(challenge ?? '')
        return
      }
      res.writeHead(403)
      res.end()
      return
    }
    if (req.method === 'POST' && url.pathname === '/webhook') {
      readBody(req)
        .then((rawBody) => {
          const signature = req.headers['x-hub-signature-256']
          if (!verifyMetaSignature(rawBody, signature, options.appSecret)) {
            res.writeHead(401)
            res.end()
            return
          }
          res.writeHead(200)
          res.end()
          let parsed = {}
          try {
            parsed = JSON.parse(rawBody.toString('utf8') || '{}')
          } catch (err) {
            console.error('[Cloud Gateway] Invalid webhook JSON', err)
            return
          }
          processWebhook(parsed).catch((err) => {
            console.error('[Cloud Gateway] Webhook processing failed', err)
          })
        })
        .catch((err) => {
          console.error('[Cloud Gateway] Failed to read webhook body', err)
          if (!res.headersSent) {
            res.writeHead(400)
            res.end()
          }
        })
      return
    }
    sendJson(res, 404, { ok: false, error: 'NOT_FOUND' })
  }

  async function handleInternal(req, res) {
    const url = new URL(req.url, 'http://localhost')
    if (req.method === 'GET' && url.pathname === '/health') {
      return sendJson(res, 200, { ...maybeAlert(), gateway: 'cloud' })
    }
    if (req.method === 'POST' && url.pathname === '/send') {
      if (!options.internalSecret || req.headers['x-internal-secret'] !== options.internalSecret) {
        return sendJson(res, 401, { ok: false, error: 'UNAUTHORIZED' })
      }
      const rawBody = await readBody(req)
      let parsed = {}
      try {
        parsed = JSON.parse(rawBody.toString('utf8') || '{}')
      } catch {
        return sendJson(res, 400, { ok: false, error: 'INVALID_JSON' })
      }
      const to = recipientPhone(parsed.jid)
      if (!to || !parsed.text) {
        return sendJson(res, 400, { ok: false, error: 'MISSING_JID_OR_TEXT' })
      }
      try {
        await sendGraphText(to, String(parsed.text))
        return sendJson(res, 200, { ok: true, jid: parsed.jid })
      } catch (err) {
        return sendJson(res, 500, { ok: false, error: err.message || 'SEND_FAILED' })
      }
    }
    return sendJson(res, 404, { ok: false, error: 'NOT_FOUND' })
  }

  function listen(server, port) {
    return new Promise((resolve, reject) => {
      server.once('error', reject)
      server.listen(port, options.host, () => {
        server.off('error', reject)
        resolve(server.address().port)
      })
    })
  }

  function close(server) {
    return new Promise((resolve) => {
      if (!server) return resolve()
      server.close(() => resolve())
    })
  }

  return {
    async start() {
      assertInternalSecret(options.internalSecret)
      if (!options.verifyToken || !options.appSecret || !options.accessToken || !options.phoneNumberId) {
        throw new Error(
          'Cloud gateway requires WHATSAPP_VERIFY_TOKEN, WHATSAPP_APP_SECRET, WHATSAPP_ACCESS_TOKEN, and WHATSAPP_PHONE_NUMBER_ID'
        )
      }
      setWhatsAppConnected(true)
      startConnectionMonitor()
      webhookServer = http.createServer(handleWebhook)
      internalServer = http.createServer((req, res) => {
        handleInternal(req, res).catch((err) => {
          console.error('[Cloud Gateway] Internal request failed', err)
          if (!res.headersSent) sendJson(res, 500, { ok: false, error: 'INTERNAL_ERROR' })
        })
      })
      const webhookPort = await listen(webhookServer, options.webhookPort)
      const internalPort = await listen(internalServer, options.internalPort)
      console.log(`Meta Cloud API gateway listening on ${webhookPort}; internal /send on ${internalPort}`)
      return { webhookPort, internalPort }
    },
    async stop() {
      stopConnectionMonitor()
      setWhatsAppConnected(false)
      await close(webhookServer)
      await close(internalServer)
      webhookServer = null
      internalServer = null
    },
  }
}

const isMain = process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href
if (isMain) {
  const gateway = createCloudGateway()
  gateway.start().catch((err) => {
    console.error(err.message)
    process.exit(1)
  })
}
