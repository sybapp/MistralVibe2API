/**
 * Shared core for MistralVibe2API.
 *
 * What the official Vibe CLI actually sends (verified against the
 * mistralai/mistral-vibe source and live v3.2.10 traffic capture, 2026-12-31):
 *
 *   POST https://api.mistral.ai/v1/chat/completions
 *   Authorization: Bearer <Vibe API key>          (key created at
 *                                                    chat.mistral.ai/code/extensions)
 *   User-Agent: mistral-client-python/Mistral-Vibe/3.2.10
 *                                                 (vibe/utils/http.py get_user_agent)
 *   Accept: text/event-stream                     (when stream: true)
 *   Accept-Encoding: gzip, deflate, br
 *   Content-Type: application/json
 *   x-affinity: <metadata.session_id>             (KV-cache session affinity)
 *
 * Platform HTTP endpoints (/v1/model-catalog, /api/vibe/whoami, /v1/billing/*)
 * use httpx2 directly with `User-Agent: python-httpx2/2.16.0`, `Accept: * / *`,
 * `Accept-Encoding: gzip, deflate, br`, and no `Content-Type`.
 *
 * From 2026-12-01 Mistral bills usage made through non-Mistral products
 * against the free API allowance instead of the Vibe allowance, so the proxy
 * rewrites every request to look exactly like the Vibe CLI: same endpoint,
 * same bearer key, same User-Agent, and nothing that names the harness in
 * front of it.
 */

import { createHash, randomBytes } from "node:crypto";
import { readFileSync } from "node:fs";
import { machine, release } from "node:os";

export const UPSTREAM_BASE = "https://api.mistral.ai/v1";
export const UPSTREAM_ORIGIN = "https://api.mistral.ai";

/**
 * The Vibe CLI release whose attribution block and User-Agent we ride. It is
 * the CLI's `vibe/__init__.py` `__version__`, and from v3.2.0 it rides every
 * provider request as the block's `version`, `agent_version` and
 * `client_version` (`vibe/core/telemetry/build_metadata.py`). Track it with
 * the CLI: the attribution is what lands a completion in the Vibe request
 * marts, and a block reporting an old CLI reads like a replayed client.
 *
 * Override with the VIBE_CLI_VERSION env var (or plugin option) when the
 * release moves, the same way VIBE_USER_AGENT overrides the User-Agent.
 */
export const VIBE_CLI_VERSION = "3.2.10";

/**
 * User-Agent of the official Vibe CLI for Mistral backend calls
 * (`vibe/utils/http.py` `get_user_agent("mistral")`).
 */
export function vibeUserAgent(version = VIBE_CLI_VERSION) {
  return `mistral-client-python/Mistral-Vibe/${version}`;
}

/**
 * Default User-Agent of the official Vibe CLI for Mistral API calls.
 * Override with the VIBE_USER_AGENT env var (or plugin option) if needed.
 */
export const VIBE_SDK_USER_AGENT = vibeUserAgent(VIBE_CLI_VERSION);

/**
 * User-Agent sent by `MistralPlatformHTTPClient` (httpx2) on platform GET
 * endpoints such as `/v1/model-catalog`, `/v1/models`, `/api/vibe/whoami`,
 * and `/v1/billing/*`. Bump when upgrading `mistral-vibe`'s pinned `httpx2`.
 */
export const VIBE_HTTPX_USER_AGENT = "python-httpx2/2.16.0";

/** Accept-Encoding sent by httpx2 / the official Vibe CLI. */
export const VIBE_ACCEPT_ENCODING = "gzip, deflate, br";

/** Mint a CLI-shaped `message_id` (`message-<24 lowercase hex>`). */
export function vibeMessageId() {
  return `message-${randomBytes(12).toString("hex")}`;
}

const STABLE_VERSION_RE = /^\d+\.\d+\.\d+$/;
const GITHUB_RELEASE_LATEST_URL =
  "https://github.com/mistralai/mistral-vibe/releases/latest";
const PYPI_MISTRAL_VIBE_URL = "https://pypi.org/pypi/mistral-vibe/json";

/** True when a configured vibeVersion explicitly opts in to tracking upstream latest. */
export function isAutoVibeVersion(value) {
  if (typeof value !== "string") return false;
  const normalized = value.trim().toLowerCase();
  return normalized === "auto" || normalized === "latest";
}

async function fetchWithTimeout(url, options, fetchImpl, timeoutMs) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  timer.unref?.();
  try {
    return await fetchImpl(url, { ...options, signal: controller.signal });
  } finally {
    clearTimeout(timer);
  }
}

/**
 * Fetch the latest stable mistral-vibe release version.
 * Uses the GitHub /releases/latest redirect first (tiny response, no API rate
 * limit), then falls back to PyPI JSON. Returns null on failure.
 */
export async function fetchLatestVibeVersion({
  fetchImpl = fetch,
  timeoutMs = 5000,
} = {}) {
  try {
    const res = await fetchWithTimeout(
      GITHUB_RELEASE_LATEST_URL,
      { method: "GET", redirect: "manual" },
      fetchImpl,
      timeoutMs
    );
    const location = res.headers?.get?.("location") ?? "";
    res.body?.cancel?.().catch?.(() => {});
    const match = location.match(/\/releases\/tag\/v?(\d+\.\d+\.\d+)\/?$/);
    if (match && STABLE_VERSION_RE.test(match[1])) {
      return match[1];
    }
  } catch {
    // fall through to PyPI
  }

  try {
    const res = await fetchWithTimeout(
      PYPI_MISTRAL_VIBE_URL,
      { method: "GET", headers: { accept: "application/json" } },
      fetchImpl,
      timeoutMs
    );
    if (!res.ok) return null;
    const data = await res.json();
    const version = typeof data?.info?.version === "string"
      ? data.info.version.trim()
      : "";
    return STABLE_VERSION_RE.test(version) ? version : null;
  } catch {
    return null;
  }
}

/**
 * Resolve the CLI version to report in the attribution block.
 * - Unset / empty: pinned to `fallback` (default VIBE_CLI_VERSION), no network.
 * - Explicit version string (e.g. "3.2.8"): pinned to that value, no network.
 * - "auto" / "latest": returns the cached latest version synchronously (starting
 *   from `fallback`) and refreshes in the background when stale without blocking.
 */
export function createVibeVersionResolver({
  version,
  fallback = VIBE_CLI_VERSION,
  autoVersion = true,
  ttlMs = 6 * 60 * 60 * 1000,
  retryMs = 10 * 60 * 1000,
  fetchVersion = fetchLatestVibeVersion,
  now = () => Date.now(),
} = {}) {
  if (!isAutoVibeVersion(version)) {
    const pinned =
      typeof version === "string" && version.trim()
        ? version.trim()
        : fallback;
    return {
      pinned: true,
      resolve: () => pinned,
      refresh: () => Promise.resolve(pinned),
    };
  }

  let current = fallback;
  let expiresAt = 0;
  let inflight = null;

  function refresh() {
    if (!autoVersion) return Promise.resolve(current);
    if (inflight) return inflight;
    inflight = (async () => {
      try {
        const fetched = await fetchVersion();
        if (typeof fetched === "string" && STABLE_VERSION_RE.test(fetched)) {
          current = fetched;
          expiresAt = now() + ttlMs;
        } else {
          expiresAt = now() + retryMs;
        }
      } catch {
        expiresAt = now() + retryMs;
      } finally {
        inflight = null;
      }
      return current;
    })();
    return inflight;
  }

  return {
    pinned: false,
    resolve() {
      if (autoVersion && now() >= expiresAt) {
        refresh().catch(() => {});
      }
      return current;
    },
    refresh,
  };
}

/**
 * The only headers forwarded from the client. Everything else the agent sent
 * (user-agent, x-stainless-*, origin, referer, x-api-key, anthropic-*, …) is
 * dropped: the upstream must not be able to tell which harness is calling.
 */
const ALLOWED_CLIENT_HEADERS = new Set(["content-type", "accept"]);

/** Headers we must never forward verbatim. */
const DROP_HEADERS = new Set([
  "host",
  "content-length",
  "transfer-encoding",
  "connection",
  "keep-alive",
  "proxy-authenticate",
  "proxy-authorization",
  "te",
  "trailer",
  "upgrade",
  "expect",
  "accept-encoding",
  "cookie",
  "user-agent",
  "referer",
  "origin",
  "x-real-ip",
  "x-forwarded-for",
  "x-forwarded-proto",
  "x-forwarded-host",
  "forwarded",
  "via",
]);

/** True when a parsed or serialized JSON body asks for a streamed completion. */
export function isStreamBody(body) {
  return parseJson(body)?.stream === true;
}

/**
 * Match the Vibe CLI's call source and Mistral's assistant-message schema.
 *
 * The CLI does not just set `call_source`: every provider request rides the
 * full session attribution the telemetry side builds
 * (vibe/core/telemetry/build_metadata.py, TelemetryRequestMetadata), and that
 * is what Mistral reads to land the completion in the Vibe request marts
 * (`quota.request_done` rows).
 *
 * Measured on a paid Vibe key after the 2026-12-01 policy took effect, the
 * attribution block is the billing switch — the key type is not:
 *
 *   any key + attribution  -> Vibe allowance, API allowance untouched
 *   any key + no metadata  -> API allowance
 *
 * (An API key with the block bills the Vibe pool just the same, so the key
 * type only gates which models the tier may call.) With `attribution: false`
 * the block is not injected and the traffic bills the API allowance, which
 * is how a user can choose to spend the smaller pool first.
 *
 * Explicit caller metadata always wins, field by field, so a client that
 * supplies its own session id keeps it.
 */
export const VIBE_CALL_SOURCE = "vibe_code";

/** The allowance pool the proxy's traffic bills, set by the attribution. */
export function poolForAttribution(attribution) {
  return attribution ? "vibe_budget" : "api_budget";
}

/** The attribution block the CLI attaches to each provider request. */
export function buildVibeAttribution(overrides = {}) {
  const version = overrides.version ?? VIBE_CLI_VERSION;
  return {
    call_source: VIBE_CALL_SOURCE,
    call_type: "main_call", // the call answering this turn's prompt
    host_kind: "local",
    session_id: undefined, // per conversation, filled in below
    agent_entrypoint: "cli",
    client_name: "vibe_cli",
    client_version: version,
    agent_version: version,
    version,
    terminal_emulator: "unknown",
    ...overrides,
  };
}

const LINUX_ARCH_MAP = {
  arm64: "aarch64",
  x64: "x86_64",
  ia32: "i686",
};

let cachedLinuxOsVersion;
let cachedMacOsVersion;

function unquoteOsReleaseValue(raw) {
  const value = raw.trim();
  if (value.length >= 2) {
    const first = value[0];
    if ((first === '"' || first === "'") && value[value.length - 1] === first) {
      const inner = value.slice(1, -1);
      return first === '"' ? inner.replace(/\\(["\\$`])/g, "$1") : inner;
    }
  }
  return value;
}

export function parseOsReleaseVersion(text) {
  const fields = {};
  for (const line of String(text).split(/\r?\n/)) {
    const trimmed = line.trim();
    if (!trimmed || trimmed.startsWith("#")) continue;
    const eq = trimmed.indexOf("=");
    if (eq === -1) continue;
    fields[trimmed.slice(0, eq).trim()] = unquoteOsReleaseValue(
      trimmed.slice(eq + 1)
    );
  }
  return fields.VERSION_ID || fields.VERSION || null;
}

function readLinuxOsVersion() {
  if (cachedLinuxOsVersion !== undefined) return cachedLinuxOsVersion;
  let found = null;
  for (const file of ["/etc/os-release", "/usr/lib/os-release"]) {
    let text;
    try {
      text = readFileSync(file, "utf8");
    } catch {
      continue;
    }
    found = parseOsReleaseVersion(text);
    break;
  }
  cachedLinuxOsVersion = found;
  return found;
}

export function parseMacProductVersion(text) {
  const match = String(text).match(
    /<key>\s*ProductVersion\s*<\/key>\s*<string>\s*([^<\s]+)\s*<\/string>/
  );
  return match ? match[1] : null;
}

function readMacOsVersion() {
  if (cachedMacOsVersion !== undefined) return cachedMacOsVersion;
  let found = null;
  try {
    found = parseMacProductVersion(
      readFileSync("/System/Library/CoreServices/SystemVersion.plist", "utf8")
    );
  } catch {
    found = null;
  }
  cachedMacOsVersion = found;
  return found;
}

/**
 * Match vibe/utils/platform.py's host facts: os.machine() aligns with
 * Python's platform.machine().lower() (e.g. aarch64/x86_64 on Linux,
 * arm64/x86_64 on macOS), Linux os_version prefers /etc/os-release
 * VERSION_ID/VERSION, and macOS os_version prefers ProductVersion from
 * SystemVersion.plist before falling back to os.release().
 */
export function hostFacts() {
  const facts = {};
  const platform = typeof process !== "undefined" ? process.platform : undefined;
  if (platform) {
    facts.os = platform === "win32" ? "windows" : platform;
  }
  // Bun can return process.arch aliases from os.machine() on Linux.
  const arch = (machine?.() || process.arch).toLowerCase();
  facts.arch = platform === "linux" ? (LINUX_ARCH_MAP[arch] ?? arch) : arch;
  const version =
    platform === "linux"
      ? readLinuxOsVersion() || release()
      : platform === "darwin"
        ? readMacOsVersion() || release()
        : release();
  if (version) facts.os_version = version;
  return facts;
}

/**
 * The fields Mistral's chat-completions endpoint takes, read from the same
 * closed schema it validates against (docs.mistral.ai openapi.yaml:
 * ChatCompletionRequest and the message, content chunk, tool call and tool
 * schemas under it, each `additionalProperties: false`). Measured on the
 * live API (2026-12-30): a field outside these lists is refused whole with
 * 422 "Extra inputs are not permitted" (code 3051), whether it is OpenAI's
 * (`store`, `user`, `logit_bias`, `prompt_cache_retention`,
 * `safety_identifier`, `max_completion_tokens`, `seed`, …) or another
 * vendor's thinking switch (`thinking`, `enable_thinking`). `metadata` is
 * the one open object in the schema, and that is where the attribution
 * block rides.
 */
const MISTRAL_REQUEST_FIELDS = new Set([
  "model", "messages", "temperature", "top_p", "max_tokens", "min_tokens",
  "stream", "stop", "random_seed", "metadata", "response_format", "tools",
  "tool_choice", "presence_penalty", "frequency_penalty", "repetition_penalty",
  "top_k", "logprobs", "top_logprobs", "prompt_logprobs",
  "top_prompt_logprobs", "n", "prediction", "parallel_tool_calls",
  "reasoning_effort", "prompt_mode", "guardrails", "prompt_cache_key",
  "service_tier", "safe_prompt",
]);
/** Message fields per role: only a tool message takes a `name`. */
const MISTRAL_MESSAGE_FIELDS = {
  system: new Set(["role", "content"]),
  user: new Set(["role", "content"]),
  assistant: new Set(["role", "content", "tool_calls", "prefix"]),
  tool: new Set(["role", "content", "tool_call_id", "name"]),
};
/** Content chunk fields per chunk `type`. */
const MISTRAL_CHUNK_FIELDS = {
  text: new Set(["type", "text"]),
  image_url: new Set(["type", "image_url"]),
  document_url: new Set(["type", "document_url", "document_name"]),
  reference_chunk: new Set(["type", "reference_ids"]),
  file_chunk: new Set(["type", "file_id"]),
  think: new Set(["type", "thinking", "signature", "closed"]),
  tool_reference_chunk: new Set([
    "type", "tool", "title", "url", "favicon", "description",
  ]),
  audio: new Set(["type", "input_audio"]),
  resource_chunk: new Set(["type", "uri", "content"]),
  resource_link_chunk: new Set(["type", "uri", "metadata"]),
  input_audio: new Set(["type", "input_audio"]),
  "text/plain": new Set(["type", "text"]),
};
/** The `image_url` object of an image chunk (OpenAI's shape, which Mistral takes). */
const MISTRAL_IMAGE_URL_FIELDS = new Set(["url", "detail"]);
/** A tool call on an assistant message; `function` holds the name and arguments. */
const MISTRAL_TOOL_CALL_FIELDS = new Set(["id", "type", "function", "index"]);
const MISTRAL_FUNCTION_CALL_FIELDS = new Set(["name", "arguments"]);
/** A tool definition; a `function` tool's `function` object holds the schema. */
const MISTRAL_TOOL_FIELDS = new Set([
  "type", "function", "tool_configuration", "library_ids", "connector_id",
  "authorization",
]);
const MISTRAL_FUNCTION_FIELDS = new Set(["name", "description", "parameters", "strict"]);

/** Keep only the fields of an object that a closed schema lists; null when none. */
function pickFields(object, allowed) {
  const out = {};
  for (const [key, value] of Object.entries(object)) {
    if (allowed.has(key)) out[key] = value;
  }
  return Object.keys(out).length ? out : null;
}

/**
 * Match the Vibe CLI's call source and Mistral's assistant-message schema.
 *
 * @param opts.attribution  false leaves the block out (bills the API allowance)
 * @param opts.version      the CLI release the block reports (default
 *                          VIBE_CLI_VERSION); pin an older one to look like
 *                          an older CLI.
 * @param opts.sessionId    the session to report (default: derived from the
 *                          conversation, in the CLI's UUID shape)
 * @param opts.hostSessionId  host conversation seed when no explicit session ID is set
 * @param opts.maxImages    cap images per request for the body's model (0 or
 *                          unset leaves them alone); the CLI's own rewrite
 * @param opts.imageLimits  the per-model ceilings (default MODEL_IMAGE_LIMITS)
 * @param opts.imageLimitOverrides  the user's own per-model counts, which win
 *                          over the measured ones
 */
export function prepareVibeRequest(
  body,
  {
    attribution = true,
    version,
    sessionId,
    hostSessionId,
    maxImages = 0,
    imageLimits,
    imageLimitOverrides,
  } = {}
) {
  if (!body || typeof body !== "object" || Array.isArray(body)) {
    throw new TypeError("request body must be a JSON object");
  }
  const metadata = body.metadata ?? {};
  if (typeof metadata !== "object" || Array.isArray(metadata)) {
    throw new TypeError("metadata must be a JSON object or null");
  }
  let result = { ...body };
  if (attribution) {
    // Platform fields follow the host: the CLI reports what it runs on, and a
    // request claiming macOS from a Linux box reads as a replayed client.
    const facts = hostFacts();
    result = {
      ...result,
      metadata: {
        ...buildVibeAttribution({ ...facts, ...(version ? { version } : {}) }),
        ...metadata,
        // the caller may name its own, but it never loses the attribution
        call_source: metadata.call_source ?? VIBE_CALL_SOURCE,
        call_type: metadata.call_type ?? "main_call",
        host_kind: metadata.host_kind ?? "local",
        terminal_emulator: metadata.terminal_emulator ?? "unknown",
        session_id: metadata.session_id ?? vibeSessionId(body, { sessionId, hostSessionId }),
        message_id: metadata.message_id ?? vibeMessageId(),
      },
    };
  }
  // The CLI advertises parallel tool calls whenever it sends tools; a harness
  // that says nothing gets that same shape.
  if (
    Array.isArray(result.tools) &&
    result.tools.length > 0 &&
    result.parallel_tool_calls === undefined
  ) {
    result.parallel_tool_calls = true;
  }
  // Assistant reasoning rides the reply, not the next request: the schema
  // drops it below, along with every other field Mistral refuses.
  result = fitMistralRequest(result);
  if (maxImages) {
    // A model's ceiling is the count it accepts; the setting is the one the
    // user turns on, so the table only picks the number.
    const limit = imageLimitFor(result.model ?? body.model, {
      defaultLimit: maxImages,
      limits: imageLimits ?? MODEL_IMAGE_LIMITS,
      overrides: imageLimitOverrides,
    });
    result = capRequestImages(result, limit).body;
  }
  return result;
}

/**
 * The body with every field Mistral's closed schema refuses left out, at
 * each level the endpoint validates: the request, each message, each
 * content chunk, each tool call, each tool definition (the field lists
 * above). The input is not mutated; an object is copied only when a field
 * of it is dropped, so a request Mistral takes as it came is sent as it
 * came.
 *
 * This is the fallback for harnesses that cannot be told which body fields
 * to send (issue #3): the request is made acceptable instead of refused
 * whole. Nothing is renamed on the way — `max_completion_tokens` is
 * dropped, not mapped onto `max_tokens` — because a rename guesses at the
 * caller's intent where a drop only forgets an optional knob. A value the
 * schema takes but the model refuses (`top_k`, `reasoning_effort`) is the
 * model's answer and is left for the model to give.
 */
export function fitMistralRequest(body) {
  const out = {};
  for (const [key, value] of Object.entries(body)) {
    if (MISTRAL_REQUEST_FIELDS.has(key)) out[key] = value;
  }
  if (Array.isArray(out.messages)) out.messages = withFitted(out.messages, fitMessage);
  if (Array.isArray(out.tools)) out.tools = withFitted(out.tools, fitTool);
  return out;
}

/**
 * The object narrowed to the schema's fields: the same object when it
 * already fits, a fresh copy when a field of it is dropped. A fresh copy
 * is safe to narrow further; the caller's object never is.
 */
function fitObject(object, allowed) {
  if (!object || typeof object !== "object" || Array.isArray(object)) return object;
  const fitted = pickFields(object, allowed);
  return fitted && Object.keys(fitted).length === Object.keys(object).length ? object : fitted ?? object;
}

/** The object with `field` replaced by `value`, copied only when the value changed. */
function withField(object, field, value) {
  return value === object[field] ? object : { ...object, [field]: value };
}

/** The array with each element fitted; the same array when every element already fits. */
function withFitted(array, fit) {
  const fitted = array.map(fit);
  return fitted.every((element, index) => element === array[index]) ? array : fitted;
}

function fitMessage(message) {
  const role = message?.role;
  // a role Mistral has no schema for is Mistral's to refuse, not ours
  const allowed = Object.hasOwn(MISTRAL_MESSAGE_FIELDS, role) ? MISTRAL_MESSAGE_FIELDS[role] : null;
  if (!allowed) return message;
  let fitted = fitObject(message, allowed);
  if (Array.isArray(fitted?.content)) fitted = withField(fitted, "content", withFitted(fitted.content, fitContentChunk));
  if (Array.isArray(fitted?.tool_calls)) fitted = withField(fitted, "tool_calls", withFitted(fitted.tool_calls, fitToolCall));
  return fitted;
}

function fitContentChunk(chunk) {
  const allowed = Object.hasOwn(MISTRAL_CHUNK_FIELDS, chunk?.type) ? MISTRAL_CHUNK_FIELDS[chunk.type] : null;
  // a chunk type Mistral has no schema for is Mistral's to refuse
  if (!allowed) return chunk;
  let fitted = fitObject(chunk, allowed);
  if (fitted.image_url && typeof fitted.image_url === "object") {
    fitted = withField(fitted, "image_url", pickFields(fitted.image_url, MISTRAL_IMAGE_URL_FIELDS) ?? fitted.image_url);
  }
  return fitted;
}

function fitToolCall(call) {
  let fitted = fitObject(call, MISTRAL_TOOL_CALL_FIELDS);
  if (fitted.function && typeof fitted.function === "object") {
    fitted = withField(fitted, "function", pickFields(fitted.function, MISTRAL_FUNCTION_CALL_FIELDS) ?? fitted.function);
  }
  return fitted;
}

function fitTool(tool) {
  let fitted = fitObject(tool, MISTRAL_TOOL_FIELDS);
  if (fitted.function && typeof fitted.function === "object") {
    fitted = withField(fitted, "function", pickFields(fitted.function, MISTRAL_FUNCTION_FIELDS) ?? fitted.function);
  }
  return fitted;
}

/**
 * The session id the CLI reports: a full lower-case UUID (`vibe --session-id
 * UUID` takes exactly that shape, and the session log names its folder after
 * the first 8 characters). A request carrying `vibe-<hex>` instead reports an
 * id no CLI release mints, so this keeps the shape.
 *
 * @param opts.sessionId  the id to report; default: derived from the conversation
 */
export function vibeSessionId(body, opts = {}) {
  if (typeof opts.sessionId === "string" && opts.sessionId) return opts.sessionId;
  if (opts.hostSessionId) {
    const bytes = createHash("sha256").update(opts.hostSessionId).digest().subarray(0, 16);
    return sessionUuid(bytes);
  }
  return uuidFromSeed(sessionFingerprint(body));
}

/** A UUID-shaped id for a conversation, from the same stable seed. */
function uuidFromSeed(hex) {
  // v4-style layout (version 4 nibble, RFC 4122 variant), computed from the
  // session seed so one conversation keeps one id across requests and processes.
  const bytes = [];
  let state = 0x811c9dc5;
  for (let i = 0; i < 16; i++) {
    // mix the seed with the byte index so blocks differ
    state = Math.imul(state ^ (hex.charCodeAt(i % hex.length) + i * 131), 0x01000193);
    bytes.push((state >>> 24) & 0xff);
  }
  return sessionUuid(bytes);
}

function sessionUuid(bytes) {
  bytes[6] = (bytes[6] & 0x0f) | 0x40;
  bytes[8] = (bytes[8] & 0x3f) | 0x80;
  const s = Buffer.from(bytes).toString("hex");
  return `${s.slice(0, 8)}-${s.slice(8, 12)}-${s.slice(12, 16)}-${s.slice(16, 20)}-${s.slice(20)}`;
}

/**
 * A stable per-conversation seed for requests that carry no id, derived from
 * the opening message. Mistral groups a session's requests by the id; a fresh
 * one per request would read as many one-request sessions.
 */
function sessionFingerprint(body) {
  const first = Array.isArray(body.messages)
    ? body.messages.find((m) => m?.role === "user")
    : undefined;
  const seed =
    typeof first?.content === "string"
      ? first.content
      : JSON.stringify(first?.content ?? body.messages?.[0] ?? "");
  // FNV-1a over the seed: short, stable across processes, no crypto needed
  let hash = 0x811c9dc5;
  for (let i = 0; i < seed.length; i++) {
    hash ^= seed.charCodeAt(i);
    hash = Math.imul(hash, 0x01000193);
  }
  return (hash >>> 0).toString(16).padStart(8, "0");
}

/**
 * Build the headers for an upstream request.
 *
 * @param incoming  client headers (Headers | plain object | array | undefined)
 * @param opts.apiKey             Vibe key to send as the bearer token
 * @param opts.userAgent          Chat/API User-Agent override (default: Vibe CLI)
 * @param opts.platformUserAgent  Platform httpx2 User-Agent override (default: python-httpx2/2.16.0)
 * @param opts.version            Vibe CLI version used in the default User-Agent
 * @param opts.method             HTTP method (GET/HEAD/bodyless DELETE omit Content-Type and default Accept to * / *)
 * @param opts.platform           true for MistralPlatformHTTPClient / httpx2 calls (httpx2 UA, Accept: * / *, no Content-Type)
 * @param opts.affinityId         session id forwarded as x-affinity for KV-cache routing
 * @param opts.extraHeaders       extra headers to set, e.g. { origin: "https://chat.mistral.ai" }
 * @param opts.body               request body (parsed or serialized), used to pick the Accept header
 * @returns Headers carrying only the official-client fingerprint
 */
export function sanitizeHeaders(incoming, opts = {}) {
  const headers = new Headers();

  if (incoming) {
    const src = incoming instanceof Headers ? incoming : new Headers(incoming);
    for (const [name, value] of src) {
      const lower = name.toLowerCase();
      if (!ALLOWED_CLIENT_HEADERS.has(lower)) continue;
      if (DROP_HEADERS.has(lower)) continue;
      headers.set(lower, value);
    }
  }

  const methodUpper = String(opts.method ?? "").toUpperCase();
  const isPlatform = Boolean(opts.platform);
  const isNoBody =
    isPlatform ||
    methodUpper === "GET" ||
    methodUpper === "HEAD" ||
    (methodUpper === "DELETE" && opts.body === undefined);
  const stream = !isNoBody && isStreamBody(opts.body);
  const clientAccept = headers.get("accept");
  if (isNoBody) {
    if (!clientAccept || clientAccept.trim() === "*/*") {
      headers.set("accept", "*/*");
    }
    headers.delete("content-type");
  } else {
    if (stream) {
      headers.set("accept", "text/event-stream");
    } else if (!clientAccept || clientAccept.trim() === "*/*") {
      // the SDK asks for JSON explicitly; a bare */* tells Mistral nothing
      headers.set("accept", "application/json");
    }
    if (!headers.has("content-type")) headers.set("content-type", "application/json");
  }

  headers.set("accept-encoding", VIBE_ACCEPT_ENCODING);

  if (opts.apiKey) headers.set("authorization", `Bearer ${opts.apiKey}`);
  headers.set(
    "user-agent",
    isPlatform
      ? (opts.platformUserAgent ?? VIBE_HTTPX_USER_AGENT)
      : (opts.userAgent ?? vibeUserAgent(opts.version ?? VIBE_CLI_VERSION))
  );

  if (opts.affinityId) {
    headers.set("x-affinity", String(opts.affinityId));
  }

  if (opts.extraHeaders) {
    for (const [name, value] of Object.entries(opts.extraHeaders)) {
      headers.set(name, String(value));
    }
  }

  return headers;
}

/**
 * Which key a request should use. An explicitly configured key (env var or
 * plugin login) wins, so agents can send a placeholder; the client's own
 * bearer token is only used when nothing is configured, or when
 * ALLOW_CLIENT_KEY is on (multi-tenant proxy).
 */
export function resolveApiKey(clientHeaders, config) {
  const auth = clientHeaders?.authorization ?? clientHeaders?.["Authorization"];
  let clientKey = null;
  if (typeof auth === "string" && /^bearer\s+/i.test(auth)) {
    clientKey = auth.replace(/^bearer\s+/i, "").trim();
  }
  clientKey = clientKey || clientHeaders?.["x-api-key"] || null;

  if (config?.apiKey && !config?.allowClientKey) return config.apiKey;
  if (config?.apiKey && config?.allowClientKey && clientKey) return clientKey;
  if (config?.apiKey) return config.apiKey;
  return clientKey || null;
}

/**
 * Static model catalog. Names verified against the live endpoints with a Vibe
 * key: `GET /v1/models` and `GET /v1/model-catalog?surface=vibe-code`.
 *
 * This list mirrors the Vibe surface (the models the catalog serves), plus the
 * `mistral-vibe-cli-*` wire names the CLI itself sends. Since CLI v3.2.0 the
 * built-in default is `mistral-large-4-0` (`DEFAULT_ACTIVE_MODEL_CONFIG` in
 * `vibe/core/config/vibe_schema.py`), and the CLI no longer ships a built-in
 * Medium 3.5: Mistral refuses that model to Vibe keys up to tier t3 (Free and
 * Pro). The catalog does keep listing `mistral-medium-latest` with the
 * `mistral-vibe-cli-latest` alias, and a FREE Vibe key measured 2026-12 can
 * still call it — so this list keeps it, under a name that says what it is.
 * Utility calls still send `mistral-vibe-cli-fast`.
 *
 * Models outside the Vibe surface (codestral, ministral, pixtral, …) are
 * deliberately absent: they route on the API surface and would bill the API
 * allowance. After sign-in the plugin merges the account's live catalog over
 * this list anyway.
 */
export const MODELS = {
  "mistral-large-4-0": {
    name: "Mistral Large 4 (CLI default)",
    limit: { context: 1048576, output: 32768 },
    reasoning: true,
    tool_call: true,
    modalities: { input: ["text", "image"] },
    attachment: true,
  },
  "mistral-medium-latest": {
    name: "Mistral Medium 3.5",
    limit: { context: 262144, output: 32768 },
    reasoning: true,
    tool_call: true,
    modalities: { input: ["text", "image"] },
    attachment: true,
  },
  // The CLI's wire names. They are whatever the catalog makes them; the labels
  // stay neutral because the catalog decides which model they reach.
  "mistral-vibe-cli-latest": {
    name: "Mistral Vibe CLI (latest)",
    limit: { context: 262144, output: 32768 },
    reasoning: true,
    tool_call: true,
    modalities: { input: ["text", "image"] },
    attachment: true,
  },
  "mistral-vibe-cli-with-tools": {
    name: "Mistral Vibe CLI with Tools",
    limit: { context: 262144, output: 32768 },
    reasoning: true,
    tool_call: true,
  },
  "mistral-vibe-cli-fast": {
    name: "Mistral Vibe CLI Fast",
    limit: { context: 262144, output: 32768 },
    tool_call: true,
  },
  // Mistral 5 (Preview), on the Vibe surface since 2026-12-30 (1M context,
  // reasoning low/high/max). Their image ceiling and API price are not
  // measured, so they carry neither: no cap, and an unknown cost.
  "mistral-5-0-flash": {
    name: "Mistral 5 Flash (Preview)",
    limit: { context: 1048576, output: 32768 },
    reasoning: true,
    tool_call: true,
  },
  "mistral-5-0-nano": {
    name: "Mistral 5 Nano (Preview)",
    limit: { context: 1048576, output: 32768 },
    reasoning: true,
    tool_call: true,
  },
  "zai-glm-5-3": {
    name: "GLM 5.3 (Mistral Hosted)",
    limit: { context: 1048576, output: 32768 },
    reasoning: true,
    tool_call: true,
  },
  "zai-glm-5-3-flash": {
    name: "GLM 5.3 Flash (Mistral Hosted)",
    limit: { context: 1048576, output: 32768 },
    reasoning: true,
    tool_call: true,
    modalities: { input: ["text", "image"] },
    attachment: true,
  },
  "zai-glm-5-3-flash-vibe-free": {
    name: "GLM 5.3 Flash (Vibe Free)",
    limit: { context: 262144, output: 32768 },
    reasoning: true,
    tool_call: true,
    modalities: { input: ["text", "image"] },
    attachment: true,
  },
  "deepseek-v4-1-flash-1017": {
    name: "DeepSeek V4.1 Flash (Mistral Hosted)",
    limit: { context: 1048576, output: 32768 },
    reasoning: true,
    tool_call: true,
    modalities: { input: ["text", "image"] },
    attachment: true,
  },
};

/* ------------------------------------------------------------------ */
/* Images per request                                                 */
/* ------------------------------------------------------------------ */

/**
 * How many images one request may carry, per model, measured on the live API
 * (2026-12) against `deepseek-v4-1-flash-1017`, `mistral-large-4-0`,
 * `mistral-medium-latest` and the `zai-glm-5-3*` names.
 *
 * The ceiling belongs to the model, not to the account: DeepSeek V4.1 Flash
 * answers HTTP 400 `Total number of images exceeds the maximum allowed of 20`
 * (code 3051) past 20, Medium 3.5 stops at 8, and Large 4 and GLM 5.3 Flash
 * take 100. `zai-glm-5-3` takes no image at all ("Image input is not enabled
 * for this model"), so it gets no ceiling and is left alone.
 *
 * A request over a model's ceiling is refused outright, which ends the agent's
 * turn; that is the failure this table lets the proxy avoid. The CLI ships no
 * such table (it caps every Mistral request at 8), so these come from probing
 * and are `null` (no capping) for a model nobody measured.
 */
export const MODEL_IMAGE_LIMITS = {
  "deepseek-v4-1-flash-1017": 20,
  "mistral-medium-latest": 8,
  "mistral-vibe-cli-latest": 8, // alias of mistral-medium-latest
  "mistral-vibe-cli-with-tools": 8, // alias of mistral-medium-latest
  "mistral-vibe-cli-fast": 8, // alias of mistral-small-2603
  "mistral-large-4-0": 100,
  "zai-glm-5-3-flash": 100,
  "zai-glm-5-3-flash-vibe-free": 100, // alias of zai-glm-5-3-flash
};

/**
 * The note that stands in for an image dropped to fit a model's ceiling, kept
 * byte-for-byte in step with the CLI's own `_DROPPED_IMAGE_TEXT`
 * (harness/runtimes/python/.../adapters/mistral.py), so a capped request reads
 * exactly like one the official CLI sent:
 *
 *   [Image removed: only the 8 most recent images are sent]
 *
 * The number is the cap this request was held to, which is the model's own
 * ceiling here rather than the CLI's fixed 8.
 */
export function droppedImageNote(kept) {
  return `[Image removed: only the ${kept} most recent images are sent]`;
}

/**
 * The image ceiling for a model: an explicit setting wins, then the measured
 * table, then the global default. `0` or a negative number means no ceiling.
 *
 * @param opts.overrides  per-model counts from the user (a partial table); they
 *   win over the measured ones, so a model can be re-tuned without a release
 * @param opts.limits     the measured table (MODEL_IMAGE_LIMITS by default)
 */
export function imageLimitFor(
  model,
  { defaultLimit = 0, limits = MODEL_IMAGE_LIMITS, overrides } = {}
) {
  if (!defaultLimit || defaultLimit < 0) return 0;
  const override = overrides?.[model];
  if (typeof override === "number" && override >= 0) return override;
  const measured = limits?.[model];
  return typeof measured === "number" && measured >= 0 ? measured : defaultLimit;
}

/**
 * Read a per-model ceiling table: a JSON object of `{ "<model id>": <count> }`,
 * or undefined when it is absent or unreadable. A count of 0 means "no
 * ceiling", which is also how a model that rejects images (or one the user
 * wants left whole) is pinned.
 */
export function parseImageLimits(value) {
  if (value === undefined || value === null || value === "") return undefined;
  const parsed = typeof value === "string" ? parseJson(value) : value;
  if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) return undefined;
  const table = {};
  for (const [model, count] of Object.entries(parsed)) {
    const number = typeof count === "number" ? count : Number(count);
    if (typeof model !== "string" || !model) continue;
    if (!Number.isFinite(number) || number < 0) continue;
    table[model] = Math.floor(number);
  }
  return Object.keys(table).length ? table : undefined;
}

/**
 * Cap the images one request carries, the way the Vibe CLI does
 * (`_keep_recent_images` in the harness's mistral adapter): walk the messages
 * from the newest to the oldest, keep the newest `limit` images, and replace
 * every older one in place with a text note.
 *
 * Replacing rather than dropping keeps the block where it was, so the
 * conversation still reads in order and the model sees that something was
 * elided. An image is any `image_url` content part, which is what both the
 * OpenAI route and the Anthropic route produce after conversion.
 *
 * @returns {{body: object, dropped: number}} the body to send (the input is
 *   untouched) and how many images were replaced
 */
export function capRequestImages(body, limit) {
  if (!limit || limit < 0 || !Array.isArray(body?.messages)) {
    return { body, dropped: 0 };
  }
  let kept = 0;
  let dropped = 0;
  const note = droppedImageNote(limit);
  // walk the messages newest-first, and each message's parts newest-first, so
  // the images kept are the most recent ones (the CLI's own order)
  const messages = body.messages.slice();
  for (let m = messages.length - 1; m >= 0; m--) {
    const message = messages[m];
    if (!Array.isArray(message?.content)) continue;
    const content = message.content.slice();
    let touched = false;
    for (let index = content.length - 1; index >= 0; index--) {
      if (content[index]?.type !== "image_url") continue;
      if (kept < limit) {
        kept++;
        continue;
      }
      content[index] = { type: "text", text: note };
      touched = true;
      dropped++;
    }
    if (touched) messages[m] = { ...message, content };
  }
  return dropped ? { body: { ...body, messages }, dropped } : { body, dropped };
}

/** Model ids that accept an Anthropic-style vision attachment. */
export function openAIModelsFromUpstream(data, baseModels) {
  const base = baseModels ?? MODELS;
  const out = {};
  for (const model of data?.data ?? []) {
    const id = model?.id;
    if (typeof id !== "string" || !id) continue;
    const known = base[id];
    out[id] = known
      ? { ...known, id }
      : {
          name: id,
          id,
          limit: { context: 131072, output: 32768 },
          tool_call: true,
        };
  }
  return out;
}

/**
 * Build a model list from the Vibe-surface catalog
 * (`GET /v1/model-catalog?surface=vibe-code`). Each entry carries its own
 * aliases, context window and capabilities, and every alias resolves to the
 * same entry on Mistral's side.
 *
 * Aliases are added as models in their own right, because Mistral accepts them
 * as `model` values and they are what the CLI actually sends: the catalog
 * lists `mistral-medium-latest` with `mistral-vibe-cli-latest` among its
 * aliases, and dropping the alias would hide the CLI's own default wire name
 * from the model picker.
 */
export function vibeCatalogFromUpstream(data, baseModels) {
  const base = baseModels ?? MODELS;
  const out = {};
  for (const entry of data?.models ?? []) {
    const id = entry?.id;
    if (typeof id !== "string" || !id) continue;
    const known = base[id];
    const context = Number(entry?.max_context_length) || 131072;
    const model = known
      ? { ...known }
      : {
          name: entry?.label ?? id,
          limit: { context, output: 32768 },
          tool_call: true,
        };
    model.name = entry?.label ?? model.name ?? id;
    model.limit = { ...model.limit, context };
    if (Array.isArray(entry?.aliases)) {
      model.aliases = entry.aliases;
    }
    out[id] = model;

    for (const alias of entry?.aliases ?? []) {
      if (typeof alias !== "string" || !alias || out[alias]) continue;
      const aliasKnown = base[alias];
      out[alias] = {
        ...(aliasKnown ?? model),
        // keep the alias's own label when the static catalog has one, so the
        // picker shows "Mistral Vibe CLI (Medium 3.5)" rather than repeating
        // the canonical entry's name
        name: aliasKnown?.name ?? `${model.name} · ${alias}`,
        limit: { ...(aliasKnown?.limit ?? model.limit) },
        id: alias,
        aliasOf: id,
      };
    }
  }
  return out;
}

function parseJson(value) {
  if (!value) return undefined;
  if (typeof value === "object") return value;
  try {
    return JSON.parse(value);
  } catch {
    return undefined;
  }
}

function truthy(value) {
  return value === "1" || value === "true" || value === "yes";
}

/** A non-negative image count, or 0 for unset, "off", or anything unparseable. */
function parseLimit(value) {
  if (value === undefined || value === null) return 0;
  if (typeof value === "boolean") return value ? 20 : 0;
  if (typeof value === "number") {
    return Number.isFinite(value) && value > 0 ? Math.floor(value) : 0;
  }
  const text = String(value).trim().toLowerCase();
  if (text === "" || text === "off" || text === "false" || text === "no") return 0;
  const number = Number(text);
  return Number.isFinite(number) && number > 0 ? Math.floor(number) : 0;
}

/** Build a runtime config from environment variables. */
export function loadConfig(env = {}) {
  const attributionOff = ["0", "false", "off", "no"].includes(
    String(env.ATTRIBUTION ?? "").toLowerCase()
  );
  const vibeVersion = env.VIBE_CLI_VERSION?.trim() || VIBE_CLI_VERSION;
  const customUserAgent = env.VIBE_USER_AGENT?.trim() || undefined;
  const effectiveVersion = isAutoVibeVersion(vibeVersion) ? VIBE_CLI_VERSION : vibeVersion;
  return {
    upstreamBase: (env.MISTRAL_UPSTREAM_BASE ?? UPSTREAM_BASE).replace(/\/+$/, ""),
    userAgent: customUserAgent ?? vibeUserAgent(effectiveVersion),
    customUserAgent,
    platformUserAgent: env.VIBE_PLATFORM_USER_AGENT?.trim() || undefined,
    // the CLI release the attribution block reports ("auto"/"latest" tracks upstream)
    vibeVersion,
    // the session id the block reports (default: a UUID derived per conversation)
    vibeSessionId: env.VIBE_SESSION_ID || null,
    // Images per request: 0 (the default) sends every image untouched; a
    // positive number caps them the way the CLI does, at the model's own
    // measured ceiling no higher than this.
    maxImages: parseLimit(env.VIBE_MAX_IMAGES),
    // Per-model counts that win over the measured table, as JSON:
    // {"deepseek-v4-1-flash-1017": 16, "mistral-large-4-0": 0}
    imageLimitOverrides: parseImageLimits(env.VIBE_IMAGE_LIMITS),
    extraHeaders: parseJson(env.VIBE_EXTRA_HEADERS),
    apiKey: env.MISTRAL_API_KEY || env.VIBE_API_KEY || null,
    allowClientKey: truthy(env.ALLOW_CLIENT_KEY),
    modelMap: parseJson(env.MODEL_MAP),
    quiet: truthy(env.QUIET),
    // The attribution block is the billing switch (measured 2026-12): with
    // it, traffic bills the Vibe allowance; without it, the API allowance.
    attribution: !attributionOff,
  };
}

/** Apply the optional model alias map to a model id. */
export function mapModel(model, modelMap) {
  if (!modelMap || typeof model !== "string") return model;
  return modelMap[model] ?? model;
}

/* ------------------------------------------------------------------ */
/* Key type: Vibe key or API key                                      */
/* ------------------------------------------------------------------ */

export const DEFAULT_CONSOLE_BASE = "https://console.mistral.ai";

/**
 * Identify what kind of key this is.
 *
 * Mistral issues two product areas of key: Vibe keys (created at
 * chat.mistral.ai/code/extensions, plan_type CHAT) and Studio/API keys
 * (plan_type API). Both call the same endpoints and both sit on the same
 * account with its two allowance pools — but their usage is billed to
 * different pools, which is what the routing strategy keys off.
 *
 * The discriminator is the whoami endpoint the CLI itself uses
 * (vibe/setup/auth/whoami.py): it answers plan_type CHAT for Vibe keys and
 * API for the others.
 *
 * @returns {keyType: "vibe"|"api"|"unknown", planType?, planName?, status?}
 *   status carries the HTTP code when whoami answered (401 = bad key);
 *   keyType is "unknown" when whoami could not be reached at all.
 */
export async function identifyKey(apiKey, opts = {}) {
  const consoleBase = (opts.consoleBase ?? DEFAULT_CONSOLE_BASE).replace(/\/+$/, "");
  const headers = sanitizeHeaders(null, {
    apiKey,
    platformUserAgent: opts.platformUserAgent,
    extraHeaders: opts.extraHeaders,
    platform: true,
  });
  // One retry on a transport error, not on an answer: whoami is a 5s-bounded
  // read, and a socket that loses its keep-alive race (common on Windows, and
  // under parallel tests) makes a naming lookup read "unknown" for a fine key.
  // An HTTP answer, a timeout included, is the endpoint's verdict and is kept.
  const whoami = async () => {
    const fetchOnce = async () => {
      const signal = AbortSignal.timeout(5000);
      try {
        const response = await fetch(`${consoleBase}/api/vibe/whoami`, { headers, signal });
        return { response };
      } catch (error) {
        return { error, timedOut: signal.aborted };
      }
    };
    const first = await fetchOnce();
    // a timed-out read is the endpoint's verdict too: do not double the wait
    if (first.response || first.timedOut) return first;
    return fetchOnce();
  };
  try {
    const { response } = await whoami();
    if (!response) return { keyType: "unknown" };
    if (response.status === 401 || response.status === 403) {
      return { keyType: "unknown", status: response.status };
    }
    if (!response.ok) {
      return { keyType: "unknown", status: response.status };
    }
    const data = await response.json().catch(() => ({}));
    const planType = typeof data?.plan_type === "string" ? data.plan_type : undefined;
    return {
      keyType: planType === "API" ? "api" : planType ? "vibe" : "unknown",
      planType,
      planName: typeof data?.plan_name === "string" ? data.plan_name : undefined,
    };
  } catch {
    // whoami unreachable: the key may still be fine, the type is just unknown
    return { keyType: "unknown" };
  }
}

/** The allowance pool a key's own usage is billed to. */
export function poolForKeyType(keyType) {
  return keyType === "api" ? "api_budget" : "vibe_budget";
}

/** The other pool, shown for context but never billed by this key. */
export function otherPool(pool) {
  return pool === "api_budget" ? "vibe_budget" : "api_budget";
}

/* ------------------------------------------------------------------ */
/* Billing: what the Vibe CLI's own account read uses                 */
/* ------------------------------------------------------------------ */

/**
 * Read the plan and the monthly budgets from Mistral's public billing API.
 * This is what the CLI itself calls (vibe/app_server/_billing.py):
 *
 *   GET {api_base}/billing/subscription  -> { plan_name, vibe_payg_enabled, ... }
 *   GET {api_base}/billing/budget        -> { vibe_budget, api_budget, ... }
 *
 * Both accept the Vibe API key as the platform credential. /budget needs the
 * see_org_inference_usage permission on the key; a 403 there is normal for
 * members without it, so failures degrade to null instead of throwing.
 */
export async function fetchBilling(apiKey, opts = {}) {
  const base = (opts.upstreamBase ?? UPSTREAM_BASE).replace(/\/+$/, "");
  const headers = sanitizeHeaders(null, {
    apiKey,
    platformUserAgent: opts.platformUserAgent,
    extraHeaders: opts.extraHeaders,
    platform: true,
  });
  const out = { subscription: null, budget: null };
  // Each read is independent: a refused or reset connection on one endpoint
  // must not take the other down with it (a pooled keep-alive socket can be
  // reset between requests, and Promise.allSettled would still discard the
  // healthy read's body).
  const read = async (path) => {
    try {
      const response = await fetch(`${base}${path}`, { headers });
      return response.ok ? await response.json().catch(() => null) : null;
    } catch {
      return null;
    }
  };
  const [subscription, budget] = await Promise.all([
    read("/billing/subscription"),
    read("/billing/budget"),
  ]);
  out.subscription = subscription;
  out.budget = budget;
  return out;
}

/** Seconds from now until an ISO reset time, or undefined when unparseable. */
function resetSpan(resetAt) {
  if (typeof resetAt !== "string") return undefined;
  const ms = Date.parse(resetAt) - Date.now();
  return ms > 0 ? Math.round(ms / 1000) : undefined;
}
const CURRENCY_SYMBOLS = { USD: "$", EUR: "€", GBP: "£" };

function money(amount, currency) {
  const symbol = CURRENCY_SYMBOLS[currency] ?? "";
  return symbol
    ? `${symbol}${amount.toFixed(2)}`
    : `${amount.toFixed(2)} ${currency ?? ""}`.trim();
}

/**
 * Turn a /billing/budget response into magpie usage windows.
 *
 * `counting` picks which window routing reads:
 *   - "all": both pools count (the quota-balanced strategy)
 *   - a pool name ("vibe_budget" / "api_budget"): only that one counts
 *   - "none": neither counts — every window is aside, so the account shows
 *     its allowances but routing never sends it traffic while an account
 *     with a counting window has room (the standby half of a preference)
 * The pool that is not counted is still attached as an `aside` window: shown
 * on the account card and in /v1/magpie/quotas, but never counted, so it
 * never pulls traffic and never holds the account.
 */
export function budgetToWindows(budget, counting = "vibe_budget") {
  const windows = [];
  for (const [key, name] of [
    ["vibe_budget", "Vibe Code"],
    ["api_budget", "API"],
  ]) {
    const pool = budget?.[key];
    if (!pool || typeof pool.usage_percentage !== "number") continue;
    const limit = Number(pool.initial_budget) || 0;
    const used = Number(pool.usage_percentage);
    const amount = Math.round(((limit * used) / 100) * 100) / 100;
    windows.push({
      name,
      used,
      limit,
      amount,
      unit: pool.currency ?? "USD",
      resetsAt: pool.reset_at ?? undefined,
      span: resetSpan(pool.reset_at),
      display: `${money(amount, pool.currency)} / ${money(limit, pool.currency)}`,
      payg_enabled: pool.payg_enabled ?? undefined,
      aside: counting !== "all" && key !== counting,
    });
  }
  return windows;
}

/**
 * USD per million tokens, from mistral.ai/pricing/api (standard tier).
 * The CLI prices a completion with the same numbers (its CompletionPricing);
 * models the Vibe plan includes without a published rate (Medium 3.5 and its
 * vibe-cli aliases) carry no price, so their cost reads as unknown rather
 * than zero.
 */
export const MODEL_PRICES = {
  "mistral-vibe-cli-latest": null, // Medium 3.5: no published API rate
  "mistral-vibe-cli-with-tools": null,
  "mistral-vibe-cli-fast": null,
  "mistral-medium-latest": null,
  "mistral-large-4-0": { input: 0.7, cachedInput: 0.07, output: 2.1 },
  "mistral-5-0-flash": null, // Preview: no published API rate measured
  "mistral-5-0-nano": null,
  "zai-glm-5-3": { input: 1.4, cachedInput: 0.14, output: 4.4 },
  "zai-glm-5-3-flash": { input: 0.15, cachedInput: 0.03, output: 0.5 },
  "zai-glm-5-3-flash-vibe-free": { input: 0.15, cachedInput: 0.03, output: 0.5 },
  "deepseek-v4-1-flash-1017": { input: 0.3, cachedInput: 0.007, output: 1.2 },
};

/**
 * Cost of one completion in USD, with the Vibe CLI's own formula
 * (harness _completion_budget.py, CompletionPricing.cost): uncached input at
 * the input rate, cached input at the cached rate, output at the output rate.
 * Returns null when the model has no published price.
 */
export function computeCost(usage, price) {
  if (!price) return null;
  const input = usage?.prompt_tokens ?? 0;
  const output = usage?.completion_tokens ?? 0;
  const cached = Math.min(input, usage?.prompt_tokens_details?.cached_tokens ?? 0);
  const cachedRate = price.cachedInput ?? price.input;
  return (
    ((input - cached) * price.input + cached * cachedRate + output * price.output) /
    1_000_000
  );
}

/** Empty per-model usage record for the stats aggregator. */
export function emptyUsageRecord() {
  return {
    requests: 0,
    input_tokens: 0,
    output_tokens: 0,
    cached_input_tokens: 0,
    cache_write_tokens: 0,
    reasoning_tokens: 0,
    cost_usd: 0,
    cost_known: true,
  };
}

/**
 * Pull the last `{ model, usage }` out of an SSE buffer (or a non-streaming
 * JSON body). Mistral reports usage on the final chunk, so the last object
 * carrying a usage field wins. Returns null when the buffer holds none.
 */
export function extractUsage(buffer) {
  if (!buffer) return null;
  const text = typeof buffer === "string" ? buffer : buffer.toString("utf8");
  let found = null;
  for (const line of text.split("\n")) {
    const trimmed = line.trim();
    if (!trimmed.startsWith("data:")) continue;
    const payload = trimmed.slice(5).trim();
    if (!payload.startsWith("{")) continue;
    try {
      const chunk = JSON.parse(payload);
      if (chunk?.usage && typeof chunk.usage === "object") {
        found = { model: chunk.model, usage: chunk.usage };
      }
    } catch {
      // partial or keep-alive line
    }
  }
  if (found) return found;
  // non-streaming body: the whole text is one JSON object
  try {
    const whole = JSON.parse(text);
    if (whole?.usage && typeof whole.usage === "object") {
      return { model: whole.model, usage: whole.usage };
    }
  } catch {
    // not a complete JSON body
  }
  return null;
}

/**
 * Fold one response's usage into a record. `cached_input_tokens` is the cache
 * hit count Mistral reports in prompt_tokens_details; `cache_write_tokens`
 * the cache writes; both optional like in the CLI's RustTokenUsage.
 */
export function accumulateUsage(record, usage, price) {
  const next = {
    requests: record.requests + 1,
    input_tokens: record.input_tokens + (usage?.prompt_tokens ?? 0),
    output_tokens: record.output_tokens + (usage?.completion_tokens ?? 0),
    cached_input_tokens:
      record.cached_input_tokens + (usage?.prompt_tokens_details?.cached_tokens ?? 0),
    cache_write_tokens:
      record.cache_write_tokens + (usage?.prompt_tokens_details?.cache_write_tokens ?? 0),
    reasoning_tokens:
      record.reasoning_tokens +
      (usage?.completion_tokens_details?.reasoning_tokens ?? 0),
    cost_usd: record.cost_usd,
    cost_known: record.cost_known,
  };
  const cost = computeCost(usage, price);
  if (cost == null) {
    next.cost_known = false;
  } else {
    next.cost_usd = Math.round((record.cost_usd + cost) * 1e6) / 1e6;
  }
  return next;
}
