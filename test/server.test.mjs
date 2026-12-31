import assert from "node:assert/strict";

import { test } from "node:test";
import http from "node:http";

import { createProxyServer } from "../src/server.mjs";
import {
  loadConfig,
  VIBE_ACCEPT_ENCODING,
  VIBE_CLI_VERSION,
  VIBE_HTTPX_USER_AGENT,
  VIBE_SDK_USER_AGENT,
} from "../src/core.mjs";
import { listenLocal } from "./listen.mjs";
import { createMockServer, stopServer } from "./mock-server.mjs";

/** Mock Mistral upstream: records requests, answers OpenAI-style. */
async function startMockUpstream() {
  const received = [];
  const server = createMockServer((req, res) => {
    const chunks = [];
    req.on("data", (c) => chunks.push(c));
    req.on("end", () => {
      const body = Buffer.concat(chunks).toString("utf8");
      received.push({ method: req.method, url: req.url, headers: req.headers, body });

      if (req.method === "GET" && req.url === "/v1/models") {
        res.writeHead(200, { "content-type": "application/json" });
        res.end(JSON.stringify({ object: "list", data: [{ id: "mistral-medium-latest" }] }));
        return;
      }

      if (req.method === "GET" && req.url === "/v1/billing/subscription") {
        res.writeHead(200, { "content-type": "application/json" });
        res.end(JSON.stringify({ plan_name: "INDIVIDUAL", vibe_payg_enabled: false }));
        return;
      }

      if (req.method === "GET" && req.url === "/v1/billing/budget") {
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
        return;
      }

      let parsed = {};
      try {
        parsed = JSON.parse(body);
      } catch {
        parsed = {};
      }

      if (parsed.stream) {
        res.writeHead(200, { "content-type": "text/event-stream" });
        const chunk = (obj) => res.write(`data: ${JSON.stringify(obj)}\n\n`);
        chunk({ choices: [{ index: 0, delta: { role: "assistant", content: "" }, finish_reason: null }] });
        chunk({ choices: [{ index: 0, delta: { content: "Hello" }, finish_reason: null }] });
        chunk({ choices: [{ index: 0, delta: { content: " there" }, finish_reason: null }] });
        chunk({
          choices: [{ index: 0, delta: {}, finish_reason: "stop" }],
          usage: { prompt_tokens: 9, completion_tokens: 4, total_tokens: 13 },
        });
        res.write("data: [DONE]\n\n");
        res.end();
        return;
      }

      res.writeHead(200, { "content-type": "application/json" });
      res.end(
        JSON.stringify({
          id: "cmpl-1",
          model: parsed.model,
          choices: [
            { index: 0, finish_reason: "stop", message: { role: "assistant", content: "Hello there" } },
          ],
          usage: { prompt_tokens: 9, completion_tokens: 4, total_tokens: 13 },
        })
      );
    });
  });
  const port = await listenLocal(server);
  return { server, received, port };
}

async function startProxy(upstreamPort, extraEnv = {}) {
  const config = loadConfig({
    MISTRAL_UPSTREAM_BASE: `http://127.0.0.1:${upstreamPort}/v1`,
    MISTRAL_API_KEY: "vibe-secret-key",
    QUIET: "1",
    ...extraEnv,
  });
  const server = createProxyServer(config);
  const port = await listenLocal(server);
  return { server, port };
}

async function readAll(res) {
  const chunks = [];
  for await (const chunk of res.body) chunks.push(chunk);
  return Buffer.concat(chunks).toString("utf8");
}

test("POST /v1/chat/completions streams through with the Vibe fingerprint", async () => {
  const upstream = await startMockUpstream();
  const proxy = await startProxy(upstream.port);

  try {
    const res = await fetch(`http://127.0.0.1:${proxy.port}/v1/chat/completions`, {
      method: "POST",
      headers: {
        "content-type": "application/json",
        authorization: "Bearer placeholder-from-agent",
        "user-agent": "claude-cli/2.0.1",
        "x-stainless-lang": "js",
        "anthropic-version": "2023-06-01",
      },
      body: JSON.stringify({
        model: "mistral-medium-latest",
        stream: true,
        messages: [{ role: "user", content: "hi" }],
      }),
    });

    assert.equal(res.status, 200);
    assert.match(res.headers.get("content-type"), /text\/event-stream/);
    const text = await readAll(res);
    assert.match(text, /Hello/);
    assert.match(text, /there/);
    assert.match(text, /\[DONE\]/);

    // the upstream saw exactly the official Vibe CLI request
    assert.equal(upstream.received.length, 1);
    const seen = upstream.received[0];
    assert.equal(seen.method, "POST");
    assert.equal(seen.url, "/v1/chat/completions");
    assert.equal(seen.headers.authorization, "Bearer vibe-secret-key");
    assert.equal(seen.headers["user-agent"], VIBE_SDK_USER_AGENT);
    assert.equal(seen.headers["x-stainless-lang"], undefined);
    assert.equal(seen.headers["anthropic-version"], undefined);
    assert.equal(seen.headers["content-type"], "application/json");
    assert.equal(seen.headers.accept, "text/event-stream");
    assert.equal(seen.headers["x-affinity"], JSON.parse(seen.body).metadata.session_id);
    assert.equal(JSON.parse(seen.body).model, "mistral-medium-latest");
  } finally {
    await stopServer(proxy.server);
    await stopServer(upstream.server);
  }
});

test("POST /v1/chat/completions passes non-streaming replies through", async () => {
  const upstream = await startMockUpstream();
  const proxy = await startProxy(upstream.port);

  try {
    const res = await fetch(`http://127.0.0.1:${proxy.port}/v1/chat/completions`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ model: "deepseek-v4-1-flash-1017", metadata: { session: "keep", example: { stream: true } }, stream: false,
        messages: [{ role: "assistant", content: "previous", reasoning_content: "thought", reasoning: "alias" }] }),
    });
    assert.equal(res.status, 200);
    const json = await res.json();
    assert.equal(json.choices[0].message.content, "Hello there");
    assert.equal(upstream.received[0].headers.accept, "application/json");
    const sent = JSON.parse(upstream.received[0].body);
    assert.equal(sent.metadata.call_source, "vibe_code");
    assert.equal(sent.metadata.session, "keep");
    assert.equal(sent.metadata.host_kind, "local", "the attribution rides along");
    // the block names the CLI release it copies (v3.2.10)
    assert.equal(sent.metadata.version, VIBE_CLI_VERSION);
    assert.equal(sent.metadata.agent_version, VIBE_CLI_VERSION);
    assert.equal(sent.metadata.client_version, VIBE_CLI_VERSION);
    assert.match(
      sent.metadata.session_id,
      /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/,
      "the server reports the CLI's UUID session shape"
    );
    assert.deepEqual(sent.messages, [{ role: "assistant", content: "previous" }]);
  } finally {
    await stopServer(proxy.server);
    await stopServer(upstream.server);
  }
});

test("POST /v1/chat/completions drops the fields Mistral refuses before forwarding", async () => {
  // Issue #3: a harness that always sends OpenAI's `store`/`user`/… would
  // otherwise be refused whole by Mistral (422, code 3051).
  const upstream = await startMockUpstream();
  const proxy = await startProxy(upstream.port);
  try {
    const res = await fetch(`http://127.0.0.1:${proxy.port}/v1/chat/completions`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({
        model: "mistral-large-4-0",
        messages: [
          { role: "system", content: "sys", name: "sys" },
          { role: "user", content: [{ type: "text", text: "hi", cache_control: { type: "ephemeral" } }] },
          { role: "assistant", content: "ok", refusal: null },
        ],
        store: false,
        user: "user-1",
        logit_bias: { "1": 1 },
        max_completion_tokens: 50,
        temperature: 0.2,
      }),
    });
    assert.equal(res.status, 200);
    const sent = JSON.parse(upstream.received[0].body);
    assert.equal(sent.store, undefined);
    assert.equal(sent.user, undefined);
    assert.equal(sent.logit_bias, undefined);
    assert.equal(sent.max_completion_tokens, undefined);
    assert.equal(sent.temperature, 0.2, "a field Mistral takes is kept");
    assert.deepEqual(sent.messages[0], { role: "system", content: "sys" });
    assert.deepEqual(sent.messages[1].content, [{ type: "text", text: "hi" }]);
    assert.deepEqual(sent.messages[2], { role: "assistant", content: "ok" });
    assert.equal(sent.metadata.call_source, "vibe_code", "the attribution still rides");
  } finally {
    await stopServer(proxy.server);
    await stopServer(upstream.server);
  }
});

test("POST /v1/chat/completions rejects invalid metadata before calling upstream", async () => {
  const upstream = await startMockUpstream();
  const proxy = await startProxy(upstream.port);
  try {
    const res = await fetch(`http://127.0.0.1:${proxy.port}/v1/chat/completions`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ model: "m", metadata: "invalid", messages: [] }),
    });
    assert.equal(res.status, 400);
    assert.match((await res.json()).error.message, /metadata must/);
    assert.equal(upstream.received.length, 0);
  } finally {
    await stopServer(proxy.server);
    await stopServer(upstream.server);
  }
});

test("POST /v1/chat/completions forwards upstream errors verbatim", async () => {
  const failing = createMockServer((req, res) => {
    req.resume();
    req.on("end", () => {
      res.writeHead(429, { "content-type": "application/json" });
      res.end(JSON.stringify({ error: { message: "rate limited", type: "rate_limit" } }));
    });
  });
  await listenLocal(failing);
  const proxy = await startProxy(failing.address().port);

  try {
    const res = await fetch(`http://127.0.0.1:${proxy.port}/v1/chat/completions`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ model: "m", messages: [] }),
    });
    assert.equal(res.status, 429);
    const json = await res.json();
    assert.equal(json.error.message, "rate limited");
  } finally {
    await stopServer(proxy.server);
    await stopServer(failing);
  }
});

test("POST /v1/messages converts streaming Anthropic traffic", async () => {
  const upstream = await startMockUpstream();
  const proxy = await startProxy(upstream.port);

  try {
    const res = await fetch(`http://127.0.0.1:${proxy.port}/v1/messages`, {
      method: "POST",
      headers: {
        "content-type": "application/json",
        "x-api-key": "placeholder",
        "anthropic-version": "2023-06-01",
      },
      body: JSON.stringify({
        model: "claude-sonnet-4-5-20250929",
        max_tokens: 64,
        stream: true,
        system: "be terse",
        messages: [{ role: "user", content: "hi" }],
      }),
    });

    assert.equal(res.status, 200);
    assert.match(res.headers.get("content-type"), /text\/event-stream/);
    const text = await readAll(res);
    assert.match(text, /event: message_start/);
    assert.match(text, /event: content_block_start/);
    assert.match(text, /"text":"Hello"/);
    assert.match(text, /event: message_delta/);
    assert.match(text, /"stop_reason":"end_turn"/);
    assert.match(text, /event: message_stop/);
    assert.match(text, /"input_tokens":9/);

    // the upstream still saw a plain Vibe CLI chat completion
    const seen = upstream.received[0];
    assert.equal(seen.headers["user-agent"], VIBE_SDK_USER_AGENT);
    assert.equal(seen.headers["x-api-key"], undefined);
    const sent = JSON.parse(seen.body);
    assert.equal(sent.model, "claude-sonnet-4-5-20250929");
    assert.equal(sent.stream, true);
    assert.equal(sent.max_tokens, 64);
    assert.equal(sent.messages[0].role, "system");
    assert.equal(sent.messages[1].content, "hi");
    assert.equal(sent.metadata.call_source, "vibe_code");
  } finally {
    await stopServer(proxy.server);
    await stopServer(upstream.server);
  }
});

test("POST /v1/messages converts non-streaming Anthropic traffic", async () => {
  const upstream = await startMockUpstream();
  const proxy = await startProxy(upstream.port);

  try {
    const res = await fetch(`http://127.0.0.1:${proxy.port}/v1/messages`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({
        model: "claude-sonnet-4-5",
        max_tokens: 32,
        messages: [{ role: "user", content: "hi" }],
      }),
    });
    assert.equal(res.status, 200);
    const json = await res.json();
    assert.equal(json.type, "message");
    assert.equal(json.role, "assistant");
    assert.equal(json.content[0].type, "text");
    assert.equal(json.content[0].text, "Hello there");
    assert.equal(json.stop_reason, "end_turn");
    assert.deepEqual(json.usage, { input_tokens: 9, output_tokens: 4 });
  } finally {
    await stopServer(proxy.server);
    await stopServer(upstream.server);
  }
});

test("POST /v1/messages/count_tokens estimates without calling upstream", async () => {
  const upstream = await startMockUpstream();
  const proxy = await startProxy(upstream.port);

  try {
    const res = await fetch(`http://127.0.0.1:${proxy.port}/v1/messages/count_tokens`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({
        model: "m",
        messages: [{ role: "user", content: "a".repeat(400) }],
      }),
    });
    assert.equal(res.status, 200);
    const json = await res.json();
    assert.equal(json.input_tokens, 100);
    assert.equal(upstream.received.length, 0);
  } finally {
    await stopServer(proxy.server);
    await stopServer(upstream.server);
  }
});

test("GET /v1/models proxies the upstream list", async () => {
  const upstream = await startMockUpstream();
  const proxy = await startProxy(upstream.port);

  try {
    const res = await fetch(`http://127.0.0.1:${proxy.port}/v1/models`, {
      headers: { authorization: "Bearer anything" },
    });
    assert.equal(res.status, 200);
    const json = await res.json();
    assert.equal(json.data[0].id, "mistral-medium-latest");
    assert.equal(upstream.received[0].headers["user-agent"], VIBE_HTTPX_USER_AGENT);
    assert.equal(upstream.received[0].headers["accept"], "*/*");
    assert.equal(upstream.received[0].headers["accept-encoding"], VIBE_ACCEPT_ENCODING);
    assert.equal(upstream.received[0].headers["content-type"], undefined);
  } finally {
    await stopServer(proxy.server);
    await stopServer(upstream.server);
  }
});

test("GET /v1/models falls back to the static catalog when upstream fails", async () => {
  const dead = createMockServer((req, res) => {
    req.resume();
    req.on("end", () => {
      res.writeHead(500);
      res.end("nope");
    });
  });
  const port = await listenLocal(dead);
  const proxy = await startProxy(port);

  try {
    const res = await fetch(`http://127.0.0.1:${proxy.port}/v1/models`);
    assert.equal(res.status, 200);
    const json = await res.json();
    assert.ok(json.data.some((m) => m.id === "mistral-medium-latest"));
    assert.ok(json.data.some((m) => m.id === "deepseek-v4-1-flash-1017"));
  } finally {
    await stopServer(proxy.server);
    await stopServer(dead);
  }
});

test("requests without any key are rejected with 401", async () => {
  const config = loadConfig({
    MISTRAL_UPSTREAM_BASE: "http://127.0.0.1:1/v1",
    QUIET: "1",
  });
  const server = createProxyServer(config);
  const port = await listenLocal(server);

  try {
    const res = await fetch(`http://127.0.0.1:${port}/v1/chat/completions`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ model: "m", messages: [] }),
    });
    assert.equal(res.status, 401);
    const json = await res.json();
    assert.match(json.error.message, /API key/);
  } finally {
    await stopServer(server);
  }
});

test("GET /health reports the service", async () => {
  const proxy = await startProxy(1);
  try {
    const res = await fetch(`http://127.0.0.1:${proxy.port}/health`);
    assert.equal(res.status, 200);
    const json = await res.json();
    assert.equal(json.service, "mistral-vibe-2api");
  } finally {
    await stopServer(proxy.server);
  }
});

test("VIBE_MAX_IMAGES caps images per model on both routes", async () => {
  const upstream = await startMockUpstream();
  const proxy = await startProxy(upstream.port, { VIBE_MAX_IMAGES: "20" });
  const many = (n) => Array.from({ length: n }, (_, i) => ({
    type: "image_url",
    image_url: { url: `data:image/png;base64,${i}` },
  }));
  const keptImages = (body) =>
    JSON.parse(body).messages
      .flatMap((m) => (Array.isArray(m.content) ? m.content : []))
      .filter((p) => p.type === "image_url").length;

  try {
    // the OpenAI route: DeepSeek's measured ceiling is 20
    await fetch(`http://127.0.0.1:${proxy.port}/v1/chat/completions`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({
        model: "deepseek-v4-1-flash-1017",
        messages: [{ role: "user", content: [{ type: "text", text: "look" }, ...many(30)] }],
      }),
    });
    assert.equal(keptImages(upstream.received[0].body), 20);

    // the Anthropic route reaches the same cap after conversion, and takes the
    // model's own ceiling rather than the global number
    await fetch(`http://127.0.0.1:${proxy.port}/v1/messages`, {
      method: "POST",
      headers: { "content-type": "application/json", "anthropic-version": "2023-06-01" },
      body: JSON.stringify({
        model: "mistral-medium-latest",
        max_tokens: 16,
        messages: [{
          role: "user",
          content: [
            { type: "text", text: "look" },
            ...Array.from({ length: 12 }, () => ({
              type: "image",
              source: { type: "base64", media_type: "image/png", data: "AAA" },
            })),
          ],
        }],
      }),
    });
    assert.equal(keptImages(upstream.received[1].body), 8, "Medium 3.5 stops at 8");
  } finally {
    await stopServer(proxy.server);
    await stopServer(upstream.server);
  }
});

test("without VIBE_MAX_IMAGES every image reaches Mistral", async () => {
  const upstream = await startMockUpstream();
  const proxy = await startProxy(upstream.port);
  const many = Array.from({ length: 30 }, (_, i) => ({
    type: "image_url",
    image_url: { url: `data:image/png;base64,${i}` },
  }));
  try {
    await fetch(`http://127.0.0.1:${proxy.port}/v1/chat/completions`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({
        model: "deepseek-v4-1-flash-1017",
        messages: [{ role: "user", content: many }],
      }),
    });
    const sent = JSON.parse(upstream.received[0].body);
    assert.equal(sent.messages[0].content.filter((p) => p.type === "image_url").length, 30);
  } finally {
    await stopServer(proxy.server);
    await stopServer(upstream.server);
  }
});

test("MODEL_MAP rewrites the model before it reaches Mistral", async () => {
  const upstream = await startMockUpstream();
  const proxy = await startProxy(upstream.port, {
    MODEL_MAP: '{"fast":"deepseek-v4-1-flash-1017"}',
  });

  try {
    await fetch(`http://127.0.0.1:${proxy.port}/v1/chat/completions`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ model: "fast", messages: [] }),
    });
    assert.equal(JSON.parse(upstream.received[0].body).model, "deepseek-v4-1-flash-1017");
  } finally {
    await stopServer(proxy.server);
    await stopServer(upstream.server);
  }
});

test("GET /usage reports local stats plus the live billing read", async () => {
  const upstream = await startMockUpstream();
  const proxy = await startProxy(upstream.port);

  try {
    // one non-streaming completion so stats have something to show
    const chat = await fetch(`http://127.0.0.1:${proxy.port}/v1/chat/completions`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ model: "deepseek-v4-1-flash-1017", messages: [] }),
    });
    assert.equal(chat.status, 200);
    await readAll(chat);

    const res = await fetch(`http://127.0.0.1:${proxy.port}/usage`, {
      headers: { authorization: "Bearer anything" },
    });
    assert.equal(res.status, 200);
    const json = await res.json();
    assert.equal(json.local.total.requests, 1);
    assert.equal(json.local.total.input_tokens, 9);
    assert.equal(json.local.total.output_tokens, 4);
    assert.equal(json.local.total.cost_known, true);
    assert.ok(json.local.total.cost_usd > 0);
    assert.ok(json.local.by_model["deepseek-v4-1-flash-1017"]);
    // billing read flows through the same upstream with the httpx2 platform fingerprint
    assert.equal(json.billing.subscription.plan_name, "INDIVIDUAL");
    assert.equal(json.billing.budget.vibe_budget.initial_budget, 300);
    for (const billingPath of ["/v1/billing/subscription", "/v1/billing/budget"]) {
      const seen = upstream.received.find((r) => r.url === billingPath);
      assert.ok(seen, `${billingPath} was called`);
      assert.equal(seen.headers["user-agent"], VIBE_HTTPX_USER_AGENT);
      assert.equal(seen.headers["accept"], "*/*");
      assert.equal(seen.headers["accept-encoding"], VIBE_ACCEPT_ENCODING);
      assert.equal(seen.headers["content-type"], undefined);
    }
  } finally {
    await stopServer(proxy.server);
    await stopServer(upstream.server);
  }
});

test("streaming completions count usage from the final chunk", async () => {
  const upstream = await startMockUpstream();
  const proxy = await startProxy(upstream.port);

  try {
    const res = await fetch(`http://127.0.0.1:${proxy.port}/v1/chat/completions`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({
        model: "deepseek-v4-1-flash-1017",
        stream: true,
        messages: [],
      }),
    });
    await readAll(res);
    const usage = await (await fetch(`http://127.0.0.1:${proxy.port}/usage`)).json();
    assert.equal(usage.local.total.requests, 1);
    assert.equal(usage.local.total.input_tokens, 9);
    assert.equal(usage.local.total.cached_input_tokens, 0);
    assert.equal(usage.local.total.cache_hit_rate, 0);
  } finally {
    await stopServer(proxy.server);
    await stopServer(upstream.server);
  }
});
