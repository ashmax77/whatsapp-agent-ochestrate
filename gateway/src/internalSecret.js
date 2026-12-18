export const DEV_INTERNAL_SECRET = 'pizza-internal-dev-secret'

const LOCAL_APP_ENVS = new Set(['development', 'local', 'test'])

export function isLocalDevelopment(appEnv = process.env.APP_ENV) {
  const env = String(appEnv || 'development').trim().toLowerCase()
  return env === '' || LOCAL_APP_ENVS.has(env)
}

export function assertInternalSecret(
  secret = process.env.INTERNAL_SECRET,
  appEnv = process.env.APP_ENV
) {
  const value = String(secret ?? '').trim()
  if (!value) {
    throw new Error('INTERNAL_SECRET must be set')
  }
  if (!isLocalDevelopment(appEnv) && value === DEV_INTERNAL_SECRET) {
    throw new Error('INTERNAL_SECRET must be a unique value outside local development')
  }
  return value
}

export function resolveInternalSecret(
  secret = process.env.INTERNAL_SECRET,
  appEnv = process.env.APP_ENV
) {
  const configured = String(secret ?? '').trim()
  if (configured) return assertInternalSecret(configured, appEnv)
  if (isLocalDevelopment(appEnv)) return DEV_INTERNAL_SECRET
  throw new Error('INTERNAL_SECRET must be set')
}
