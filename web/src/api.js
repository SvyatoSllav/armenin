// Единственная точка общения с Gateway. Ошибки приходят конвертом
// {"error": {"code","message"}} — здесь он превращается в исключение.
async function handle(response) {
  const payload = await response.json().catch(() => null)
  if (!response.ok) {
    const error = new Error(payload?.error?.message || `HTTP ${response.status}`)
    error.code = payload?.error?.code || 'http_error'
    throw error
  }
  return payload
}

export const api = {
  get: (path) => fetch(path).then(handle),
  post: (path, body) =>
    fetch(path, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body ?? {}),
    }).then(handle),
  upload: (path, blob, fields = {}) => {
    const form = new FormData()
    form.append('audio', blob, 'record.webm')
    Object.entries(fields).forEach(([key, value]) => {
      if (value !== null && value !== undefined) form.append(key, value)
    })
    return fetch(path, { method: 'POST', body: form }).then(handle)
  },
}

export const audioUrl = {
  content: (name) => `/api/audio/${encodeURIComponent(name)}`,
  reference: (ref) => `/api/reference/${encodeURIComponent(ref)}`,
  attempt: (id, from, to) => `/api/attempts/${id}/audio?from_ms=${from}&to_ms=${to}`,
  abxClip: (name) => `/api/abx/clip/${encodeURIComponent(name)}`,
  dialogue: (name) => `/api/dialogue/audio/${encodeURIComponent(name)}`,
}

// Замедление 0.7× не меняет высоту тона (F1.3-С3).
export function play(url, rate = 1) {
  const audio = new Audio(url)
  audio.preservesPitch = true
  audio.mozPreservesPitch = true
  audio.webkitPreservesPitch = true
  audio.playbackRate = rate
  return audio.play().catch(() => {})
}

export function playSequence(urls) {
  return urls.reduce(
    (chain, url) =>
      chain.then(
        () =>
          new Promise((resolve) => {
            const audio = new Audio(url)
            audio.onended = resolve
            audio.onerror = resolve
            audio.play().catch(resolve)
          })
      ),
    Promise.resolve()
  )
}
