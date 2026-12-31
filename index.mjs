/**
 * MistralVibe2API — magpie / OpenCode provider plugin.
 *
 * Turns a Mistral Vibe API key into a provider every agent can use. Each
 * request is forwarded to Mistral's official Vibe endpoint
 * (https://api.mistral.ai/v1/chat/completions) with the fingerprint of the
 * Vibe CLI itself: `mistral-client-python/Mistral-Vibe/<version>` on chat and
 * single-model requests, `python-httpx2/2.16.0` on platform GET endpoints,
 * with every header that could name the calling harness stripped.
 *
 * Every account's key is typed — Vibe key or API key — at login and, for
 * accounts that predate the typing, on first use: the type is written back
 * to the account so it costs one whoami call per key, not one per read. The
 * usage hook then reports the allowance pool that key's usage is actually
 * billed to, which is what the routing preference keys off.
 *
 * Add it with:
 *   magpie plugin add /path/to/MistralVibe2API
 *   magpie plugin login mistral-vibe
 */

import {
  budgetToWindows,
  createVibeVersionResolver,
  DEFAULT_CONSOLE_BASE,
  fetchBilling,
  identifyKey,
  isAutoVibeVersion,
  loadConfig,
  MODELS,
  openAIModelsFromUpstream,
  parseImageLimits,
  poolForAttribution,
  prepareVibeRequest,
  sanitizeHeaders,
  UPSTREAM_BASE,
  VIBE_CLI_VERSION,
  vibeCatalogFromUpstream,
} from "./src/core.mjs";

const PROVIDER = "mistral-vibe";

/** Options accepted as the plugin's second argument (plugins.json "options"). */
function resolveOptions(options = {}) {
  return {
    upstreamBase: (options.upstreamBase ?? UPSTREAM_BASE).replace(/\/+$/, ""),
    consoleBase: (options.consoleBase ?? DEFAULT_CONSOLE_BASE).replace(/\/+$/, ""),
    userAgent: options.userAgent,
    platformUserAgent: options.platformUserAgent,
    extraHeaders: options.extraHeaders,
    usageUrl: options.usageUrl,
    // The CLI release the attribution block reports. Defaults to
    // VIBE_CLI_VERSION (no network). Set a custom version string (e.g. "3.2.8")
    // to override it, or "auto" / "latest" to track upstream releases.
    vibeVersion: isAutoVibeVersion(options.vibeVersion)
      ? "auto"
      : typeof options.vibeVersion === "string" && options.vibeVersion.trim()
        ? options.vibeVersion.trim()
        : VIBE_CLI_VERSION,
    autoVersion: options.autoVersion === undefined ? true : Boolean(options.autoVersion),
    // The session the attribution block names; default: a UUID derived per
    // conversation, in the shape `vibe --session-id` takes.
    vibeSessionId: options.vibeSessionId ?? null,
    // Images per request. The switch the provider editor shows is a boolean;
    // a number in the options file is taken as it is. Off (the default) sends
    // every image; on caps them at each model's own measured ceiling.
    maxImages:
      typeof options.maxImages === "number"
        ? options.maxImages
        : options.maxImages === true
          ? 1
          : 0,
    // Per-model counts, either a JSON string or an object, that win over the
    // measured table: {"deepseek-v4-1-flash-1017": 16, "mistral-large-4-0": 0}
    imageLimitOverrides: parseImageLimits(options.imageLimits),
    // Whether the Vibe attribution block rides each request. Measured
    // (2026-12): the block is the billing switch and the key type is not —
    // any key with it bills the Vibe allowance, any key without it the API
    // allowance. Turn it off to spend the smaller API pool first.
    attribution: options.attribution === undefined ? true : Boolean(options.attribution),
    // keyPreference is obsolete: it assumed the key type picks the pool,
    // which the attribution block overrides for every key type. Still
    // accepted so old options files load; it no longer does anything.
  };
}

// Kept local on purpose: magpie treats every exported function as a plugin,
// so the plugin itself is only reachable through the default { id, server }
// export below (the OpenCode v1 shape).
const MistralVibePlugin = async (input, options = {}) => {
  const opts = resolveOptions(options);
  const client = input?.client;
  const versionResolver = createVibeVersionResolver({
    version: opts.vibeVersion,
    autoVersion: opts.autoVersion,
  });
  if (!versionResolver.pinned && opts.autoVersion) {
    versionResolver.refresh().catch(() => {});
  }

  /**
   * Whether the image cap is on, read the way magpie hands its switches over:
   * a `Plugin options` switch lives in settings and reaches the plugin through
   * `input.magpie.option(provider, key)`, not through the package options.
   * The Options JSON's own `maxImages` counts too, so either way of turning it
   * on works; the switch only says on/off, so it uses the default 20.
   */
  function maxImagesNow() {
    const fromSwitch = input?.magpie?.option?.(PROVIDER, "maxImages");
    if (fromSwitch === true) return opts.maxImages || 20;
    return opts.maxImages;
  }

  /**
   * The per-model ceiling table from the Options JSON editor (`imageLimits`),
   * re-read each time so an edit lands without restarting the plugin.
   */
  function imageLimitOverridesNow() {
    return parseImageLimits(options.imageLimits) ?? opts.imageLimitOverrides;
  }

  /**
   * The account's key type: what authorize stored, or a fresh whoami read
   * for accounts that signed in before the type was recorded. A type read
   * this way is written back to the account, so recognition costs one
   * whoami call per key rather than one per read.
   *
   * The write follows the community pattern for a non-conditional
   * auth.set: re-read the account and drop the write when anything changed
   * underneath us (a sign-out or refresh that landed while whoami was
   * pending), and treat a failed write as best effort — this read still
   * uses the detected type.
   */
  async function keyTypeOf(getAuth) {
    const auth = await getAuth();
    const stored = auth?.metadata?.keyType;
    if (stored === "vibe" || stored === "api") return stored;

    const info = await identifyKey(auth?.key, opts);
    if (info.keyType !== "vibe" && info.keyType !== "api") return info.keyType;

    if (client?.auth?.set && auth) {
      try {
        const snapshot = JSON.stringify(auth);
        if (JSON.stringify(await getAuth()) === snapshot) {
          await client.auth.set({
            path: { id: PROVIDER },
            body: {
              ...auth,
              metadata: {
                ...auth.metadata,
                keyType: info.keyType,
                planType: info.planType,
                planName: info.planName,
              },
            },
          });
        }
      } catch {
        // persisting is best effort: routing still uses the detected type
      }
    }
    return info.keyType;
  }

  /**
   * Which pool routing reads for this account: the one this proxy's traffic
   * actually bills, which the attribution block decides — the Vibe pool with
   * it on, the API pool with it off, for every key type (measured 2026-12:
   * the block is the billing switch, the key type only gates model access).
   * The other pool rides along as an aside window: shown on the card, never
   * pulling traffic, since only out-of-band usage (a direct API call, Studio)
   * consumes it.
   */

  return {
    "chat.headers"({ model, sessionID }, { headers }) {
      if (model?.providerID === PROVIDER && sessionID && opts.attribution && !opts.vibeSessionId) {
        headers["x-vibe-host-session"] = encodeURIComponent(sessionID);
      }
    },

    config: async (cfg) => {
      cfg.provider ??= {};
      cfg.provider[PROVIDER] ??= {
        name: "Mistral Vibe",
        npm: "@ai-sdk/openai-compatible", // chat completions, as Mistral serves it
        api: opts.upstreamBase,
        models: MODELS,
      };
    },

    auth: {
      provider: PROVIDER,
      /**
       * Switches the provider's editor lists under "Plugin options". The image
       * cap is off by default: on, it is the CLI's own rewrite (keep the newest
       * N images, replace older ones with a note), with N taken per model.
       */
      options: [
        {
          key: "maxImages",
          label: "Cap images per request",
          labels: { zh: "限制单次请求的图片数量" },
          description:
            "Off by default. Mistral refuses a request that carries more images than the " +
            "model accepts, which ends the agent's turn. When on, only the newest images " +
            "are sent (DeepSeek V4.1 Flash 20, Medium 3.5 8, Large 4 and GLM 5.3 Flash 100), " +
            "and older ones are replaced by the CLI's own note, word for word. " +
            "Per-model limits go in the Options JSON (imageLimits).",
          descriptions: {
            zh:
              "默认关闭。Mistral 对每个模型限制了单次请求能带的图片数，超过就直接报错，" +
              "整轮 agent 都会中断。开启后只发送最新的图片（DeepSeek V4.1 Flash 20 张、" +
              "Medium 3.5 8 张、Large 4 与 GLM 5.3 Flash 100 张），更旧的图片会被替换成" +
              "官方 CLI 的原句，一字不差。要改各模型的具体数字，用 Options 里的 imageLimits。",
          },
          default: false,
        },
      ],
      methods: [
        {
          type: "api",
          label: "Mistral API key",
          placeholder: "mstrl_…",
          prompts: [
            {
              type: "password",
              key: "apiKey",
              message: "Mistral API key",
              placeholder: "mstrl_…（Vibe key 或 API key 均可，登录时会标明类型）",
              validate: (value) =>
                String(value ?? "").trim() ? undefined : "key is required",
            },
          ],
          /**
           * Validate the key and record what it is. The account is labelled
           * "vibe · …1f01" or "api · …1f01" so the two kinds are tellable
           * apart in the account list, and the type is kept in metadata for
           * the usage hook's pool choice.
           */
          async authorize(inputs) {
            const key = String(inputs?.apiKey ?? inputs?.key ?? "").trim();
            if (!key) return { type: "failed", error: "key is required" };

            const info = await identifyKey(key, opts);
            if (info.status === 401 || info.status === 403) {
              return {
                type: "failed",
                error: `Mistral refused the key (${info.status}); check it and try again`,
              };
            }
            const keyType = info.keyType; // "vibe" | "api" | "unknown"
            const tail = key.length > 4 ? `…${key.slice(-4)}` : key;
            return {
              type: "success",
              key,
              accountId: `${keyType} · ${tail}`,
              metadata: {
                keyType,
                planType: info.planType,
                planName: info.planName,
                checkedAt: new Date().toISOString(),
              },
            };
          },
        },
      ],
      async loader(getAuth) {
        const auth = await getAuth();
        if (auth?.type !== "api") return {};
        const apiKey = auth.key;
        // Accounts that signed in before key typing existed get recognised
        // here, once: the type is written back for later reads.
        keyTypeOf(getAuth).catch(() => {});
        return {
          baseURL: opts.upstreamBase,
          apiKey,
          async fetch(input, init) {
            const url = input instanceof Request ? input.url : String(input);
            const pathname = new URL(url).pathname.replace(/\/+$/, "");
            const incoming = new Headers(init?.headers ?? (input instanceof Request ? input.headers : undefined));
            let body = init?.body;
            const method = init?.method ?? (input instanceof Request ? input.method : "GET");
            const methodUpper = method.toUpperCase();
            const resolvedVersion = versionResolver.resolve();
            let prepared;
            if (methodUpper === "POST" && pathname.endsWith("/chat/completions")) {
              if (body === undefined && input instanceof Request) body = await input.clone().text();
              if (body instanceof ArrayBuffer || ArrayBuffer.isView(body)) {
                body = new TextDecoder().decode(body);
              }
              if (typeof body === "string") {
                prepared = prepareVibeRequest(JSON.parse(body), {
                  attribution: opts.attribution,
                  version: resolvedVersion,
                  sessionId: opts.vibeSessionId,
                  hostSessionId: incoming.get("x-vibe-host-session"),
                  maxImages: maxImagesNow(),
                  imageLimitOverrides: imageLimitOverridesNow(),
                });
                body = JSON.stringify(prepared);
              }
            }
            // In mistral-vibe 3.2.10, GET /v1/models (list), /v1/model-catalog,
            // and /v1/billing/* share the httpx2 platform client; single-model
            // GET /v1/models/<id> uses MistralCatalogueFetcher's Vibe UA.
            const isPlatform =
              methodUpper === "GET" &&
              (pathname.endsWith("/models") ||
                pathname.endsWith("/model-catalog") ||
                pathname.endsWith("/connectors/bootstrap") ||
                pathname.endsWith("/api/vibe/whoami") ||
                pathname.includes("/billing/"));
            const headers = sanitizeHeaders(incoming, {
              apiKey,
              userAgent: opts.userAgent,
              platformUserAgent: opts.platformUserAgent,
              version: resolvedVersion,
              method: methodUpper,
              platform: isPlatform,
              affinityId: prepared?.metadata?.session_id,
              extraHeaders: opts.extraHeaders,
              body: prepared ?? body,
            });
            return fetch(input, { ...init, ...(body === undefined ? {} : { body }), headers });
          },
        };
      },
      // Mistral exposes the plan and both monthly allowances (Vibe Code and
      // API are separate pools) on the public billing API the CLI itself
      // reads: /v1/billing/subscription and /v1/billing/budget. /budget needs
      // the see_org_inference_usage permission; without it we still report
      // the plan. A usageUrl option overrides all of this.
      async usage(getAuth) {
        const auth = await getAuth();
        if (auth?.type !== "api") return {};

        if (opts.usageUrl) {
          try {
            const response = await fetch(opts.usageUrl, {
              headers: sanitizeHeaders(null, {
                apiKey: auth.key,
                platformUserAgent: opts.platformUserAgent,
                extraHeaders: opts.extraHeaders,
                platform: true,
              }),
            });
            if (!response.ok) {
              return { error: `usage endpoint answered ${response.status}`, windows: [] };
            }
            const data = await response.json();
            const windows = [];
            if (data?.used != null && data?.limit != null) {
              windows.push({
                name: data.name ?? "monthly",
                used: Number(data.used),
                limit: Number(data.limit),
                unit: data.unit ?? "requests",
              });
            }
            return { plan: data?.plan, user: data?.user, windows };
          } catch (error) {
            return { error: String(error?.message ?? error), windows: [] };
          }
        }

        try {
          const keyType = await keyTypeOf(getAuth);
          const billing = await fetchBilling(auth.key, opts);
          const planName = billing.subscription?.plan_name ?? auth.metadata?.planName;
          const plan = planName
            ? `${planName} · ${keyType === "unknown" ? "unknown" : keyType} key`
            : undefined;

          if (!billing.budget) {
            // 403/404 on /budget (no permission, self-hosted): plan only.
            return plan ? { plan } : {};
          }
          const windows = budgetToWindows(
            billing.budget,
            poolForAttribution(opts.attribution)
          );
          if (!windows.length) return plan ? { plan } : {};
          return { plan, windows };
        } catch (error) {
          return { error: String(error?.message ?? error), windows: [] };
        }
      },
    },

    provider: {
      id: PROVIDER,
      async models(provider, { auth } = {}) {
        if (auth?.type !== "api") return provider.models;
        const platformHeaders = sanitizeHeaders(null, {
          apiKey: auth.key,
          platformUserAgent: opts.platformUserAgent,
          extraHeaders: opts.extraHeaders,
          platform: true,
        });
        // Both /v1/model-catalog and GET /v1/models (list) go through
        // ModelCatalogClient's httpx2 client in mistral-vibe 3.2.10.
        try {
          const catalog = await fetch(
            `${opts.upstreamBase}/model-catalog?surface=vibe-code`,
            { headers: platformHeaders }
          );
          if (catalog.ok) {
            const data = await catalog.json();
            const merged = vibeCatalogFromUpstream(data, provider.models);
            if (Object.keys(merged).length) return merged;
          }
        } catch {
          // fall through to /v1/models
        }
        try {
          const response = await fetch(`${opts.upstreamBase}/models`, { headers: platformHeaders });
          if (!response.ok) return provider.models;
          const data = await response.json();
          const merged = openAIModelsFromUpstream(data, provider.models);
          return Object.keys(merged).length ? merged : provider.models;
        } catch {
          return provider.models;
        }
      },
    },
  };
};

export default { id: PROVIDER, server: MistralVibePlugin };

// Helpers for tests; an object export is never treated as a plugin.
export const _internal = { resolveOptions, sanitizeHeaders, loadConfig };
