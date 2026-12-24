import assert from "node:assert/strict";

import { test } from "node:test";
import http from "node:http";

import plugin from "../index.mjs";
import {
  VIBE_ACCEPT_ENCODING,
  VIBE_CLI_VERSION,
  VIBE_HTTPX_USER_AGENT,
  VIBE_SDK_USER_AGENT,
} from "../src/core.mjs";
import { listenLocal } from "./listen.mjs";
import { createMockServer, stopServer } from "./mock-server.mjs";

const mockClient = {
  auth: { set: async () => {}, remove: async () => {} },
  app: { log: async () => {} },
  config: { get: async () => ({}) },
};

test("plugin default export exposes id and server", () => {
  assert.equal(plugin.id, "mistral-vibe");
  assert.equal(typeof plugin.server, "function");
});

test("config hook declares the provider without touching existing ones", async () => {
  const hooks = await plugin.server({ client: mockClient }, {});
  const cfg = { provider: { existing: { name: "Existing" } } };
  await hooks.config(cfg);

  assert.ok(cfg.provider.existing, "existing providers survive");
  const provider = cfg.provider["mistral-vibe"];
  assert.ok(provider);
  assert.equal(provider.name, "Mistral Vibe");
  assert.equal(provider.npm, "@ai-sdk/openai-compatible");
  assert.equal(provider.api, "https://api.mistral.ai/v1");
  assert.ok(provider.models["mistral-medium-latest"]);

  // idempotent: a second run does not overwrite user configuration
  cfg.provider["mistral-vibe"].name = "Customized";
  await hooks.config(cfg);
  assert.equal(cfg.provider["mistral-vibe"].name, "Customized");
});

test("loader returns a fetch that rewrites the request fingerprint", async () => {
  // mock upstream capturing the forwarded request
  const seen = [];
  const upstream = createMockServer((req, res) => {
    const chunks = [];
    req.on("data", (c) => chunks.push(c));
    req.on("end", () => {
      seen.push({ url: req.url, headers: req.headers, body: Buffer.concat(chunks).toString() });
      res.writeHead(200, { "content-type": "application/json" });
      res.end(JSON.stringify({ ok: true }));
    });
  });
  await listenLocal(upstream, 30000);

  try {
    const hooks = await plugin.server({ client: mockClient }, {
      upstreamBase: `http://127.0.0.1:${upstream.address().port}/v1`,
    });
    const loaded = await hooks.auth.loader(async () => ({ type: "api", key: "vibe-key" }));
    assert.equal(loaded.baseURL, `http://127.0.0.1:${upstream.address().port}/v1`);

    const response = await loaded.fetch(
      `http://127.0.0.1:${upstream.address().port}/v1/chat/completions`,
      {
        method: "POST",
        headers: {
          "content-type": "application/json",
          authorization: "Bearer vibe-key",
          "user-agent": "some-harness/1.0",
          "x-title": "Some Harness",
        },
        body: JSON.stringify({ model: "mistral-medium-latest", stream: true,
          metadata: { session: "keep" },
          messages: [{ role: "assistant", content: "previous", reasoning_content: "thought" }] }),
      }
    );

    assert.equal(response.status, 200);
    assert.equal(seen.length, 1);
    assert.equal(seen[0].headers.authorization, "Bearer vibe-key");
    assert.equal(seen[0].headers["user-agent"], VIBE_SDK_USER_AGENT);
    assert.equal(seen[0].headers["accept-encoding"], VIBE_ACCEPT_ENCODING);
    assert.equal(seen[0].headers["x-title"], undefined);
    assert.equal(seen[0].headers.accept, "text/event-stream");
    assert.equal(seen[0].url, "/v1/chat/completions");
    assert.equal(JSON.parse(seen[0].body).model, "mistral-medium-latest");
    const sentMetadata = JSON.parse(seen[0].body).metadata;
    assert.equal(sentMetadata.call_source, "vibe_code");
    assert.equal(sentMetadata.session, "keep");
    assert.equal(sentMetadata.host_kind, "local", "the attribution rides along");
    assert.equal(sentMetadata.version, VIBE_CLI_VERSION, "the block names the CLI release");
    assert.equal(sentMetadata.terminal_emulator, "unknown");
    assert.match(sentMetadata.message_id, /^message-[0-9a-f]{24}$/);
    assert.equal(seen[0].headers["x-affinity"], sentMetadata.session_id);
    assert.match(
      sentMetadata.session_id,
      /^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/,
      "the plugin reports the CLI's UUIDv4 session shape too"
    );
    assert.deepEqual(JSON.parse(seen[0].body).messages, [{ role: "assistant", content: "previous" }]);

    const request = new Request(`${loaded.baseURL}/chat/completions`, {
      method: "POST",
      body: JSON.stringify({ model: "mistral-medium-latest", metadata: { call_source: "custom" },
        messages: [{ role: "assistant", content: null, reasoning: "thought", tool_calls: [] }] }),
    });
    assert.equal((await loaded.fetch(request)).status, 200);
    assert.equal(request.bodyUsed, false);
    assert.equal(JSON.parse(seen[1].body).metadata.call_source, "custom");
    assert.deepEqual(JSON.parse(seen[1].body).messages, [{ role: "assistant", content: null, tool_calls: [] }]);
    assert.equal((await loaded.fetch(`${loaded.baseURL}/models`)).status, 200);
    assert.equal(seen[2].body, "");
    assert.equal(seen[2].headers["user-agent"], VIBE_HTTPX_USER_AGENT);
    assert.equal(seen[2].headers.accept, "*/*");
    assert.equal(seen[2].headers["content-type"], undefined);

    assert.equal((await loaded.fetch(`${loaded.baseURL}/models/mistral-large-4-0`)).status, 200);
    assert.equal(seen[3].headers["user-agent"], VIBE_SDK_USER_AGENT);
    assert.equal(seen[3].headers.accept, "*/*");
    assert.equal(seen[3].headers["content-type"], undefined);

    const typedBody = new TextEncoder().encode(
      JSON.stringify({ model: "mistral-large-4-0", messages: [{ role: "user", content: "bytes" }] })
    );
    assert.equal(
      (await loaded.fetch(`${loaded.baseURL}/chat/completions`, { method: "POST", body: typedBody })).status,
      200
    );
    assert.equal(JSON.parse(seen[4].body).metadata.call_source, "vibe_code");
    assert.equal(seen[4].headers["x-affinity"], JSON.parse(seen[4].body).metadata.session_id);

    for (const path of ["/v1/connectors/bootstrap?supports_mcp=true", "/api/vibe/whoami"]) {
      await loaded.fetch(new URL(path, loaded.baseURL));
      assert.equal(seen.at(-1).headers["user-agent"], VIBE_HTTPX_USER_AGENT);
      assert.equal(seen.at(-1).headers["content-type"], undefined);
    }
  } finally {
    await stopServer(upstream);
  }
});

test("the loader drops the fields Mistral refuses before forwarding", async () => {
  // Issue #3: magpie hands the plugin the body its own translation made,
  // and an agent behind it may have sent OpenAI's `store`/`user`/… that
  // Mistral refuses whole (422, code 3051).
  const seen = [];
  const upstream = createMockServer((req, res) => {
    const chunks = [];
    req.on("data", (c) => chunks.push(c));
    req.on("end", () => {
      seen.push(Buffer.concat(chunks).toString());
      res.writeHead(200, { "content-type": "application/json" });
      res.end(JSON.stringify({ ok: true }));
    });
  });
  await listenLocal(upstream, 30950);
  try {
    const base = `http://127.0.0.1:${upstream.address().port}`;
    const hooks = await plugin.server({ client: mockClient }, { upstreamBase: `${base}/v1` });
    const loaded = await hooks.auth.loader(async () => ({ type: "api", key: "k" }));
    const response = await loaded.fetch(`${base}/v1/chat/completions`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({
        model: "mistral-large-4-0",
        messages: [
          { role: "user", content: "hi", name: "bob" },
          { role: "assistant", content: null, refusal: null, tool_calls: [
            { id: "c1", type: "function", function: { name: "f", arguments: "{}" }, cache_control: { type: "ephemeral" } },
          ] },
        ],
        store: false,
        safety_identifier: "s",
        tools: [{ type: "function", function: { name: "f", parameters: { type: "object" }, cache_control: { type: "ephemeral" } } }],
      }),
    });
    assert.equal(response.status, 200);
    const sent = JSON.parse(seen[0]);
    assert.equal(sent.store, undefined);
    assert.equal(sent.safety_identifier, undefined);
    assert.deepEqual(sent.messages[0], { role: "user", content: "hi" });
    assert.deepEqual(sent.messages[1].tool_calls, [
      { id: "c1", type: "function", function: { name: "f", arguments: "{}" } },
    ]);
    assert.deepEqual(sent.tools, [
      { type: "function", function: { name: "f", parameters: { type: "object" } } },
    ]);
  } finally {
    await new Promise((r) => upstream.close(r));
  }
});

test("replay CLI tool input across host sessions without forwarding host headers", async (t) => {
  const hooks = await plugin.server({}, {});
  const loaded = await hooks.auth.loader(async () => ({
    type: "api", key: "dummy", metadata: { keyType: "api" },
  }));
  t.mock.method(globalThis, "fetch", async (_, init) => init);
  const input = {
    model: "mistral-large-4-0", stream: true, reasoning_effort: "high",
    messages: [{ role: "user", content: "hi" }],
    tools: [{ type: "function", function: {
      name: "example", parameters: { type: "object", examples: [{ stream: true }] },
    } }],
  };
  async function replay(sessionID, body = input) {
    const headers = {};
    await hooks["chat.headers"]({ model: { providerID: plugin.id }, sessionID }, { headers });
    const sent = await loaded.fetch(loaded.baseURL + "/chat/completions", {
      method: "POST", headers, body: JSON.stringify(body),
    });
    const { metadata, ...payload } = JSON.parse(sent.body);
    assert.deepEqual(payload, { ...body, parallel_tool_calls: true });
    assert.equal(sent.headers.get("accept"), body.stream ? "text/event-stream" : "application/json");
    assert.equal(sent.headers.get("x-affinity"), metadata.session_id);
    assert.equal(sent.headers.has("x-vibe-host-session"), false);
    return metadata.session_id;
  }
  const first = await replay("session-a");
  assert.match(first, /^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/);
  assert.notEqual(await replay("session-b"), first);
  assert.equal(await replay("session-a", { ...input, stream: false, messages: [] }), first);
  const headers = {};
  await hooks["chat.headers"]({ model: { providerID: "other" }, sessionID: "other" }, { headers });
  assert.deepEqual(headers, {});
});

test("loader without an api login returns no baseURL", async () => {
  const hooks = await plugin.server({ client: mockClient }, {});
  const loaded = await hooks.auth.loader(async () => ({ type: "oauth" }));
  assert.deepEqual(loaded, {});
});

test("auth declares an api-key method and no oauth flow", async () => {
  const hooks = await plugin.server({ client: mockClient }, {});
  assert.equal(hooks.auth.provider, "mistral-vibe");
  assert.equal(hooks.auth.methods.length, 1);
  assert.equal(hooks.auth.methods[0].type, "api");
  assert.match(hooks.auth.methods[0].label, /API key/);
});

test("auth declares the image cap as an off-by-default switch with Chinese copy", async () => {
  const hooks = await plugin.server({ client: mockClient }, {});
  const option = hooks.auth.options?.find((o) => o.key === "maxImages");
  assert.ok(option, "the provider editor lists the cap");
  assert.equal(option.default, false, "off unless the user turns it on");
  assert.match(option.descriptions.zh, /图片/);
  assert.match(option.descriptions.zh, /20/);
  assert.match(option.description, /newest images/);
});

test("the loader applies the cap when the switch is on", async () => {
  const seen = [];
  const upstream = createMockServer((req, res) => {
    const chunks = [];
    req.on("data", (c) => chunks.push(c));
    req.on("end", () => {
      seen.push(Buffer.concat(chunks).toString());
      res.writeHead(200, { "content-type": "application/json" });
      res.end(JSON.stringify({ ok: true }));
    });
  });
  await listenLocal(upstream, 30900);
  try {
    const base = `http://127.0.0.1:${upstream.address().port}`;
    const images = Array.from({ length: 30 }, (_, i) => ({
      type: "image_url",
      image_url: { url: `data:image/png;base64,${i}` },
    }));
    const body = JSON.stringify({
      model: "deepseek-v4-1-flash-1017",
      messages: [{ role: "user", content: images }],
    });
    const countKept = () =>
      JSON.parse(seen.at(-1)).messages[0].content.filter((p) => p.type === "image_url").length;

    for (const [option, expected] of [[true, 20], [false, 30]]) {
      const hooks = await plugin.server({ client: mockClient }, {
        upstreamBase: `${base}/v1`,
        maxImages: option,
      });
      const loaded = await hooks.auth.loader(async () => ({ type: "api", key: "k" }));
      await loaded.fetch(`${base}/v1/chat/completions`, {
        method: "POST",
        headers: { "content-type": "application/json" },
        body,
      });
      assert.equal(countKept(), expected, `maxImages: ${option}`);
    }
  } finally {
    await new Promise((r) => upstream.close(r));
  }
});

test("the loader honours a per-model image table from the options", async () => {
  const seen = [];
  const upstream = createMockServer((req, res) => {
    const chunks = [];
    req.on("data", (c) => chunks.push(c));
    req.on("end", () => {
      seen.push(Buffer.concat(chunks).toString());
      res.writeHead(200, { "content-type": "application/json" });
      res.end(JSON.stringify({ ok: true }));
    });
  });
  await listenLocal(upstream, 30950);
  try {
    const base = `http://127.0.0.1:${upstream.address().port}`;
    const images = Array.from({ length: 30 }, (_, i) => ({
      type: "image_url",
      image_url: { url: `data:image/png;base64,${i}` },
    }));
    // magpie's options editor hands options as JSON, so imageLimits may arrive
    // as a string or as an object; both are accepted
    const hooks = await plugin.server({ client: mockClient }, {
      upstreamBase: `${base}/v1`,
      maxImages: 20,
      imageLimits: '{"deepseek-v4-1-flash-1017": 5}',
    });
    const loaded = await hooks.auth.loader(async () => ({ type: "api", key: "k" }));
    await loaded.fetch(`${base}/v1/chat/completions`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({
        model: "deepseek-v4-1-flash-1017",
        messages: [{ role: "user", content: images }],
      }),
    });
    const kept = JSON.parse(seen[0]).messages[0].content.filter(
      (p) => p.type === "image_url"
    ).length;
    assert.equal(kept, 5, "the user's own count wins over the measured 20");
  } finally {
    await new Promise((r) => upstream.close(r));
  }
});

test("the Plugin options switch reaches the plugin through input.magpie", async () => {
  const seen = [];
  const upstream = createMockServer((req, res) => {
    const chunks = [];
    req.on("data", (c) => chunks.push(c));
    req.on("end", () => {
      seen.push(Buffer.concat(chunks).toString());
      res.writeHead(200, { "content-type": "application/json" });
      res.end(JSON.stringify({ ok: true }));
    });
  });
  await listenLocal(upstream, 30970);
  try {
    const base = `http://127.0.0.1:${upstream.address().port}`;
    const images = Array.from({ length: 30 }, (_, i) => ({
      type: "image_url",
      image_url: { url: `data:image/png;base64,${i}` },
    }));
    // magpie hands a Plugin options switch over as input.magpie.option(...)
    const input = {
      client: mockClient,
      magpie: { option: (provider, key) => (provider === "mistral-vibe" && key === "maxImages" ? true : false) },
    };
    const hooks = await plugin.server(input, { upstreamBase: `${base}/v1` });
    const loaded = await hooks.auth.loader(async () => ({ type: "api", key: "k" }));
    await loaded.fetch(`${base}/v1/chat/completions`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({
        model: "deepseek-v4-1-flash-1017",
        messages: [{ role: "user", content: images }],
      }),
    });
    const kept = JSON.parse(seen[0]).messages[0].content.filter(
      (p) => p.type === "image_url"
    ).length;
    assert.equal(kept, 20, "the switch alone turns the cap on");

    // the same input with the switch off leaves every image alone
    seen.length = 0;
    const offInput = { client: mockClient, magpie: { option: () => false } };
    const offHooks = await plugin.server(offInput, { upstreamBase: `${base}/v1` });
    const offLoaded = await offHooks.auth.loader(async () => ({ type: "api", key: "k" }));
    await offLoaded.fetch(`${base}/v1/chat/completions`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({
        model: "deepseek-v4-1-flash-1017",
        messages: [{ role: "user", content: images }],
      }),
    });
    assert.equal(
      JSON.parse(seen[0]).messages[0].content.filter((p) => p.type === "image_url").length,
      30
    );
  } finally {
    await new Promise((r) => upstream.close(r));
  }
});

test("authorize labels a Vibe key and stores its type", async () => {
  const mock = await startAccountMock({ planType: "CHAT" });

  try {
    const hooks = await plugin.server({ client: mockClient }, {
      consoleBase: `http://127.0.0.1:${mock.port}`,
    });
    const method = hooks.auth.methods[0];
    const result = await method.authorize({ apiKey: "vibekey" });
    assert.equal(result.type, "success");
    assert.equal(result.key, "vibekey");
    assert.equal(result.accountId, "vibe · …ekey");
    assert.equal(result.metadata.keyType, "vibe");
    assert.equal(result.metadata.planType, "CHAT");
    assert.equal(result.metadata.planName, "INDIVIDUAL");
    assert.ok(result.metadata.checkedAt);
  } finally {
    mock.check();
    await stopServer(mock.server);
  }
});

test("authorize labels an API key differently", async () => {
  const mock = await startAccountMock({ planType: "API" });

  try {
    const hooks = await plugin.server({ client: mockClient }, {
      consoleBase: `http://127.0.0.1:${mock.port}`,
    });
    const result = await hooks.auth.methods[0].authorize({ apiKey: "apikey" });
    assert.equal(result.type, "success");
    assert.equal(result.accountId, "api · …ikey");
    assert.equal(result.metadata.keyType, "api");
  } finally {
    mock.check();
    await stopServer(mock.server);
  }
});

test("authorize refuses a key Mistral rejects", async () => {
  const refused = createMockServer((req, res) => {
    req.resume();
    req.on("end", () => {
      res.writeHead(401);
      res.end();
    });
  });
  await listenLocal(refused, 30100);

  try {
    const hooks = await plugin.server({ client: mockClient }, {
      consoleBase: `http://127.0.0.1:${refused.address().port}`,
    });
    const result = await hooks.auth.methods[0].authorize({ apiKey: "badkey" });
    assert.equal(result.type, "failed");
    assert.match(result.error, /401/);
  } finally {
    await stopServer(refused);
  }
});

test("authorize accepts the key with an unknown type when whoami is unreachable", async () => {
  const hooks = await plugin.server({ client: mockClient }, {
    consoleBase: "http://127.0.0.1:1",
  });
  const result = await hooks.auth.methods[0].authorize({ apiKey: "offlinekey" });
  assert.equal(result.type, "success");
  assert.equal(result.metadata.keyType, "unknown");
  assert.equal(result.accountId, "unknown · …ekey");
});

test("authorize requires a key", async () => {
  const hooks = await plugin.server({ client: mockClient }, {});
  const result = await hooks.auth.methods[0].authorize({ apiKey: "   " });
  assert.equal(result.type, "failed");
});

/* ---------------- backfilling the type onto existing keys ---------------- */

/** A client that records auth.set calls and can swap the stored auth. */
function recordingClient(initial) {
  let stored = initial;
  const sets = [];
  return {
    sets,
    get stored() {
      return stored;
    },
    swap(next) {
      stored = next;
    },
    auth: {
      set: async ({ body }) => {
        sets.push(body);
        stored = body;
      },
      remove: async () => {},
    },
    app: { log: async () => {} },
  };
}

test("an account that predates key typing is recognised and written back", async () => {
  const mock = await startAccountMock({ planType: "CHAT" });

  try {
    // an old login: {type:"api", key} with no metadata
    const legacyAuth = { type: "api", key: "vibekey" };
    const client = recordingClient(legacyAuth);
    const hooks = await plugin.server({ client }, {
      upstreamBase: `http://127.0.0.1:${mock.port}/v1`,
      consoleBase: `http://127.0.0.1:${mock.port}`,
    });
    const getAuth = async () => client.stored;

    const usage = await hooks.auth.usage(getAuth);
    assert.equal(usage.plan, "INDIVIDUAL · vibe key");
    assert.equal(usage.windows[0].aside, false, "the Vibe pool counts");

    // the detected type was written back to the account
    assert.equal(client.sets.length, 1, "one write-back");
    assert.equal(client.sets[0].metadata.keyType, "vibe");
    assert.equal(client.sets[0].key, "vibekey", "the key is preserved");

    // and the next read no longer asks whoami
    const seenBefore = mock.seen.length;
    await hooks.auth.usage(getAuth);
    const whoamiCalls = mock.seen.filter((r) => r.url === "/api/vibe/whoami").length;
    assert.equal(whoamiCalls, 1, "whoami is asked once per key, not once per read");
    assert.ok(mock.seen.length >= seenBefore);
  } finally {
    mock.check();
    await stopServer(mock.server);
  }
});

test("the loader backfills the type for an account that never opens usage", async () => {
  const mock = await startAccountMock({ planType: "API" });

  try {
    const client = recordingClient({ type: "api", key: "apikey" });
    const hooks = await plugin.server({ client }, {
      upstreamBase: `http://127.0.0.1:${mock.port}/v1`,
      consoleBase: `http://127.0.0.1:${mock.port}`,
    });
    const loaded = await hooks.auth.loader(async () => client.stored);
    assert.equal(loaded.baseURL, `http://127.0.0.1:${mock.port}/v1`);
    // the loader does not block on the recognition
    assert.equal(typeof loaded.fetch, "function");

    await new Promise((r) => setTimeout(r, 50));
    assert.equal(client.sets.length, 1, "the type was written back");
    assert.equal(client.sets[0].metadata.keyType, "api");
  } finally {
    mock.check();
    await stopServer(mock.server);
  }
});

test("a sign-out that lands while whoami is pending wins: no write-back", async () => {
  const mock = await startAccountMock({ planType: "CHAT" });

  try {
    const client = recordingClient({ type: "api", key: "vibekey" });
    const hooks = await plugin.server({ client }, {
      upstreamBase: `http://127.0.0.1:${mock.port}/v1`,
      consoleBase: `http://127.0.0.1:${mock.port}`,
    });
    // the hook reads the account once, keyTypeOf reads it again, and while
    // whoami is in flight the account is replaced — so the re-read before
    // the write sees the new account and the write is dropped
    const original = client.stored;
    let reads = 0;
    const getAuth = async () => {
      reads += 1;
      if (reads <= 2) return original;
      client.swap({ type: "api", key: "otherkey" });
      return client.stored;
    };
    await hooks.auth.usage(getAuth);
    assert.equal(client.sets.length, 0, "the write is dropped when the account moved");
  } finally {
    mock.check();
    await stopServer(mock.server);
  }
});

test("an unreachable whoami leaves the account untouched and still reads usage", async () => {
  const mock = await startAccountMock({ planType: "CHAT" });

  try {
    const client = recordingClient({ type: "api", key: "vibekey" });
    const hooks = await plugin.server({ client }, {
      upstreamBase: `http://127.0.0.1:${mock.port}/v1`,
      consoleBase: "http://127.0.0.1:1",
    });
    const usage = await hooks.auth.usage(async () => client.stored);
    assert.equal(client.sets.length, 0, "nothing is written when the type is unknown");
    assert.equal(usage.windows[0].aside, false, "unknown keys keep the Vibe pool counting");
  } finally {
    mock.check();
    await stopServer(mock.server);
  }
});

test("an account whose write-back fails still reads usage", async () => {
  const mock = await startAccountMock({ planType: "CHAT" });

  try {
    const stored = { type: "api", key: "vibekey" };
    const client = {
      auth: {
        set: async () => {
          throw new Error("disk full");
        },
        remove: async () => {},
      },
      app: { log: async () => {} },
    };
    const hooks = await plugin.server({ client }, {
      upstreamBase: `http://127.0.0.1:${mock.port}/v1`,
      consoleBase: `http://127.0.0.1:${mock.port}`,
    });
    const usage = await hooks.auth.usage(async () => stored);
    assert.equal(usage.plan, "INDIVIDUAL · vibe key");
    assert.equal(usage.windows.length, 2);
  } finally {
    mock.check();
    await stopServer(mock.server);
  }
});

test("usage hook stays empty without a usageUrl", async () => {
  const hooks = await plugin.server({ client: mockClient }, {});
  const usage = await hooks.auth.usage(async () => ({ type: "api", key: "k" }));
  assert.deepEqual(usage, {});
});

/**
 * A mock serving whoami (console) and the billing endpoints (api), with the
 * whoami plan_type and the budget shape configurable.
 */
async function startAccountMock({ planType = "CHAT", budget = true } = {}) {
  const seen = [];
  /** The first request-level problem, raised to the awaiters below. */
  let lastError = null;
  const server = createMockServer((req, res) => {
    const chunks = [];
    req.on("data", (c) => chunks.push(c));
    req.on("end", () => {
      seen.push({ url: req.url, headers: req.headers });
      if (req.url === "/api/vibe/whoami") {
        res.writeHead(200, { "content-type": "application/json" });
        res.end(JSON.stringify({ plan_type: planType, plan_name: "INDIVIDUAL" }));
        return;
      }
      if (req.url === "/v1/billing/subscription") {
        res.writeHead(200, { "content-type": "application/json" });
        res.end(JSON.stringify({ plan_name: "INDIVIDUAL", vibe_payg_enabled: false }));
        return;
      }
      if (req.url === "/v1/billing/budget" && budget) {
        // An assertion inside a request handler must not leave the client
        // hanging: a failed assert throws out of this callback, the response
        // never reaches the readiness wait below, and the test times out with a
        // misleading error. Answer, then fail the wait with the real reason.
        const uaError =
          req.headers["user-agent"] === VIBE_HTTPX_USER_AGENT &&
          req.headers["accept"] === "*/*" &&
          req.headers["content-type"] === undefined
            ? null
            : new Error(
                `budget request sent headers ${JSON.stringify({
                  "user-agent": req.headers["user-agent"],
                  accept: req.headers["accept"],
                  "content-type": req.headers["content-type"],
                })}`
              );
        res.writeHead(200, { "content-type": "application/json" });
        res.end(
          JSON.stringify({
            vibe_budget: {
              usage_percentage: 13.92,
              initial_budget: 300,
              currency: "USD",
              reset_at: "2026-12-01T00:00:00Z",
              payg_enabled: false,
            },
            api_budget: {
              usage_percentage: 0.92,
              initial_budget: 30,
              currency: "USD",
              reset_at: "2026-12-01T00:00:00Z",
              payg_enabled: false,
            },
          })
        );
        if (uaError) lastError = uaError;
        return;
      }
      res.writeHead(404);
      res.end();
    });
  });
  const port = await listenLocal(server, 30200);
  return {
    server,
    seen,
    port,
    /** Throws the request-level failure, if one was recorded. */
    check() {
      if (lastError) throw lastError;
    },
  };
}

test("usage hook reads the billing API and reports both pools", async () => {
  const mock = await startAccountMock({ planType: "CHAT" });

  try {
    const hooks = await plugin.server({ client: mockClient }, {
      upstreamBase: `http://127.0.0.1:${mock.port}/v1`,
      consoleBase: `http://127.0.0.1:${mock.port}`,
    });
    const usage = await hooks.auth.usage(async () => ({ type: "api", key: "k" }));
    assert.equal(usage.plan, "INDIVIDUAL · vibe key");
    assert.equal(usage.windows.length, 2);
    const [vibe, api] = usage.windows;
    assert.equal(vibe.name, "Vibe Code");
    assert.equal(vibe.used, 13.92);
    assert.equal(vibe.limit, 300);
    assert.equal(vibe.amount, 41.76);
    assert.equal(vibe.resetsAt, "2026-12-01T00:00:00Z");
    assert.equal(api.name, "API");
    assert.equal(api.limit, 30);
  } finally {
    mock.check();
    await stopServer(mock.server);
  }
});

test("usage hook reports the plan alone when /budget is forbidden", async () => {
  const mock = await startAccountMock({ planType: "API", budget: false });

  try {
    const hooks = await plugin.server({ client: mockClient }, {
      upstreamBase: `http://127.0.0.1:${mock.port}/v1`,
      consoleBase: `http://127.0.0.1:${mock.port}`,
    });
    const usage = await hooks.auth.usage(async () => ({ type: "api", key: "k" }));
    assert.deepEqual(usage, { plan: "INDIVIDUAL · api key" });
  } finally {
    mock.check();
    await stopServer(mock.server);
  }
});

test("usage hook stays empty when billing is unreachable", async () => {
  const hooks = await plugin.server({ client: mockClient }, {
    upstreamBase: "http://127.0.0.1:1/v1",
    consoleBase: "http://127.0.0.1:1",
  });
  const usage = await hooks.auth.usage(async () => ({ type: "api", key: "k" }));
  assert.deepEqual(usage, {});
});

test("attribution on (default): every key type's traffic bills the Vibe pool", async () => {
  const mock = await startAccountMock({ planType: "CHAT" });

  try {
    const hooks = await plugin.server({ client: mockClient }, {
      upstreamBase: `http://127.0.0.1:${mock.port}/v1`,
      consoleBase: `http://127.0.0.1:${mock.port}`,
    });
    // Measured 2026-12: the attribution block is the billing switch, not the
    // key type — an API key with the block bills the Vibe allowance too. So
    // the counting window follows the attribution, for every key type, and
    // magpie's routing sees both keys on the same pool.
    for (const keyType of ["vibe", "api"]) {
      const usage = await hooks.auth.usage(async () => ({
        type: "api",
        key: "k",
        metadata: { keyType },
      }));
      const [vibe, api] = usage.windows;
      assert.equal(vibe.aside, false, `${keyType} key: the Vibe pool counts`);
      assert.equal(api.aside, true, `${keyType} key: the API pool only displays`);
    }
  } finally {
    mock.check();
    await stopServer(mock.server);
  }
});

test("attribution off: the traffic bills the API pool instead", async () => {
  const mock = await startAccountMock({ planType: "CHAT" });

  try {
    const hooks = await plugin.server({ client: mockClient }, {
      upstreamBase: `http://127.0.0.1:${mock.port}/v1`,
      consoleBase: `http://127.0.0.1:${mock.port}`,
      attribution: false,
    });
    for (const keyType of ["vibe", "api"]) {
      const usage = await hooks.auth.usage(async () => ({
        type: "api",
        key: "k",
        metadata: { keyType },
      }));
      assert.ok(
        usage.windows,
        `${keyType} key: windows present (${JSON.stringify(usage)}, server saw ${JSON.stringify(mock.seen.map((s) => s.url))})`
      );
      const [vibe, api] = usage.windows;
      assert.equal(vibe.aside, true, `${keyType} key: the Vibe pool only displays`);
      assert.equal(api.aside, false, `${keyType} key: the API pool counts`);
    }
  } finally {
    mock.check();
    await stopServer(mock.server);
  }
});

test("a legacy keyPreference option is accepted and ignored", async () => {
  const mock = await startAccountMock({ planType: "CHAT" });

  try {
    const hooks = await plugin.server({ client: mockClient }, {
      upstreamBase: `http://127.0.0.1:${mock.port}/v1`,
      consoleBase: `http://127.0.0.1:${mock.port}`,
      keyPreference: "api", // obsolete: no effect on the pool
    });
    const usage = await hooks.auth.usage(async () => ({
      type: "api",
      key: "k",
      metadata: { keyType: "vibe" },
    }));
    const [vibe] = usage.windows;
    assert.equal(vibe.aside, false, "attribution stays the switch, not the preference");
  } finally {
    mock.check();
    await stopServer(mock.server);
  }
});

test("an unknown key type still reports the Vibe pool as counting", async () => {
  const mock = await startAccountMock({ planType: "CHAT" });

  try {
    const hooks = await plugin.server({ client: mockClient }, {
      upstreamBase: `http://127.0.0.1:${mock.port}/v1`,
      consoleBase: `http://127.0.0.1:1`, // whoami unreachable: type stays unknown
    });
    const usage = await hooks.auth.usage(async () => ({ type: "api", key: "k" }));
    const [vibe] = usage.windows;
    assert.equal(vibe.aside, false, "unknown keys keep the Vibe pool counting");
  } finally {
    mock.check();
    await stopServer(mock.server);
  }
});

test("usage hook reads a configured usage endpoint", async () => {
  const upstream = createMockServer((req, res) => {
    req.resume();
    req.on("end", () => {
      assert.equal(req.headers["user-agent"], VIBE_HTTPX_USER_AGENT);
      assert.equal(req.headers["accept"], "*/*");
      assert.equal(req.headers["content-type"], undefined);
      res.writeHead(200, { "content-type": "application/json" });
      res.end(JSON.stringify({ plan: "Pro", used: 37, limit: 100 }));
    });
  });
  await listenLocal(upstream, 30300);

  try {
    const hooks = await plugin.server({ client: mockClient }, {
      usageUrl: `http://127.0.0.1:${upstream.address().port}/usage`,
    });
    const usage = await hooks.auth.usage(async () => ({ type: "api", key: "k" }));
    assert.equal(usage.plan, "Pro");
    assert.equal(usage.windows[0].used, 37);
    assert.equal(usage.windows[0].limit, 100);
  } finally {
    await stopServer(upstream);
  }
});

test("provider.models merges the upstream list, falling back on failure", async () => {
  const upstream = createMockServer((req, res) => {
    req.resume();
    req.on("end", () => {
      if (req.url === "/v1/models") {
        res.writeHead(200, { "content-type": "application/json" });
        res.end(JSON.stringify({ data: [{ id: "mistral-medium-latest" }, { id: "brand-new" }] }));
        return;
      }
      res.writeHead(404);
      res.end();
    });
  });
  await listenLocal(upstream, 30400);

  try {
    const hooks = await plugin.server({ client: mockClient }, {
      upstreamBase: `http://127.0.0.1:${upstream.address().port}/v1`,
    });
    const providerModels = await hooks.provider.models(
      { models: { "mistral-medium-latest": { name: "Static" } } },
      { auth: { type: "api", key: "k" } }
    );
    assert.ok(providerModels["mistral-medium-latest"]);
    assert.equal(providerModels["brand-new"].name, "brand-new");

    // no auth: the configured list is returned untouched
    const untouched = await hooks.provider.models({ models: { a: {} } }, {});
    assert.deepEqual(untouched, { a: {} });
  } finally {
    await stopServer(upstream);
  }
});

test("provider.models prefers the Vibe-surface catalog", async () => {
  const upstream = createMockServer((req, res) => {
    req.resume();
    req.on("end", () => {
      if (req.url === "/v1/model-catalog?surface=vibe-code") {
        res.writeHead(200, { "content-type": "application/json" });
        res.end(
          JSON.stringify({
            models: [
              {
                id: "mistral-medium-latest",
                label: "Mistral Medium 3.5",
                aliases: ["mistral-vibe-cli-latest"],
                max_context_length: 262144,
              },
            ],
          })
        );
        return;
      }
      res.writeHead(404);
      res.end();
    });
  });
  await listenLocal(upstream, 30500);

  try {
    const hooks = await plugin.server({ client: mockClient }, {
      upstreamBase: `http://127.0.0.1:${upstream.address().port}/v1`,
    });
    const models = await hooks.provider.models(
      { models: {} },
      { auth: { type: "api", key: "k" } }
    );
    assert.equal(models["mistral-medium-latest"].name, "Mistral Medium 3.5");
    assert.equal(models["mistral-medium-latest"].limit.context, 262144);
  } finally {
    await stopServer(upstream);
  }
});

test("provider.models falls back to /v1/models when the catalog 404s", async () => {
  const upstream = createMockServer((req, res) => {
    req.resume();
    req.on("end", () => {
      if (req.url === "/v1/models") {
        res.writeHead(200, { "content-type": "application/json" });
        res.end(JSON.stringify({ data: [{ id: "mistral-medium-latest" }, { id: "brand-new" }] }));
        return;
      }
      res.writeHead(404);
      res.end();
    });
  });
  await listenLocal(upstream, 30600);

  try {
    const hooks = await plugin.server({ client: mockClient }, {
      upstreamBase: `http://127.0.0.1:${upstream.address().port}/v1`,
    });
    const models = await hooks.provider.models(
      { models: { "mistral-medium-latest": { name: "Static" } } },
      { auth: { type: "api", key: "k" } }
    );
    assert.ok(models["mistral-medium-latest"]);
    assert.equal(models["brand-new"].name, "brand-new");
  } finally {
    await stopServer(upstream);
  }
});

test("provider.models keeps the static list when the upstream fails", async () => {
  const hooks = await plugin.server({ client: mockClient }, {
    upstreamBase: "http://127.0.0.1:1/v1",
  });
  const base = { models: { "mistral-medium-latest": { name: "Static" } } };
  const result = await hooks.provider.models(base, { auth: { type: "api", key: "k" } });
  assert.deepEqual(result, base.models);
});
