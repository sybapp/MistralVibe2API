import assert from "node:assert/strict";
import http from "node:http";
import os from "node:os";
import { test } from "node:test";

import {
  capRequestImages,
  createVibeVersionResolver,
  droppedImageNote,
  fetchLatestVibeVersion,
  hostFacts,
  imageLimitFor,
  isAutoVibeVersion,
  isStreamBody,
  loadConfig,
  mapModel,
  MODEL_IMAGE_LIMITS,
  MODELS,
  openAIModelsFromUpstream,
  parseImageLimits,
  parseMacProductVersion,
  parseOsReleaseVersion,
  prepareVibeRequest,
  resolveApiKey,
  sanitizeHeaders,
  UPSTREAM_BASE,
  VIBE_ACCEPT_ENCODING,
  VIBE_CLI_VERSION,
  VIBE_HTTPX_USER_AGENT,
  VIBE_SDK_USER_AGENT,
  vibeSessionId,
  vibeUserAgent,
} from "../src/core.mjs";

test("prepareVibeRequest preserves metadata and tool history without mutating input", () => {
  const body = {
    metadata: { session: "keep" },
    reasoning_effort: "high",
    messages: [
      { role: "user", content: "question", reasoning: "keep" },
      { role: "assistant", content: null, reasoning_content: "thought", reasoning: null,
        tool_calls: [{ id: "call-1", type: "function", function: { name: "lookup", arguments: "{}" } }] },
      { role: "tool", tool_call_id: "call-1", content: "result", reasoning: "keep" },
      { role: "assistant", content: "answer", reasoning_content: "" },
    ],
  };
  const original = structuredClone(body);
  const prepared = prepareVibeRequest(body);

  // the caller's own metadata survives, the attribution rides alongside it
  assert.equal(prepared.metadata.call_source, "vibe_code");
  assert.equal(prepared.metadata.session, "keep");
  // Mistral rejects reasoning fields on assistant messages (422)
  assert.deepEqual(prepared.messages[1], {
    role: "assistant",
    content: null,
    tool_calls: [{ id: "call-1", type: "function", function: { name: "lookup", arguments: "{}" } }],
  });
  assert.deepEqual(prepared.messages[3], { role: "assistant", content: "answer" });
  // a reasoning field is refused on every role, not just the assistant's
  assert.deepEqual(prepared.messages[0], { role: "user", content: "question" });
  assert.deepEqual(prepared.messages[2], { role: "tool", tool_call_id: "call-1", content: "result" });
  // the input is untouched
  assert.deepEqual(body, original);
});

test("prepareVibeRequest drops the OpenAI fields Mistral's closed schema refuses", () => {
  // Issue #3: every one of these is refused whole with 422 "Extra inputs are
  // not permitted" (measured 2026-12-30), and most harnesses cannot be told
  // to leave them out.
  const body = {
    model: "mistral-large-4-0",
    messages: [{ role: "user", content: "hi" }],
    store: false,
    user: "user-1",
    logit_bias: { "1": 1 },
    prompt_cache_retention: "24h",
    safety_identifier: "abc",
    max_completion_tokens: 99,
    seed: 7,
    thinking: { type: "enabled", budget_tokens: 100 },
    enable_thinking: true,
    verbosity: "low",
    // Mistral's own fields stay as they came
    temperature: 0.2,
    prompt_cache_key: "cache-1",
    parallel_tool_calls: true,
    response_format: { type: "json_object" },
  };
  const prepared = prepareVibeRequest(body);
  assert.deepEqual(
    Object.keys(prepared).sort(),
    ["messages", "metadata", "model", "parallel_tool_calls", "prompt_cache_key", "response_format", "temperature"],
    "only fields Mistral's schema lists reach the wire"
  );
});

test("prepareVibeRequest drops incompatible fields inside messages, chunks and tools", () => {
  const toolCall = { id: "call-1", type: "function", function: { name: "lookup", arguments: "{}" } };
  const body = {
    model: "mistral-large-4-0",
    messages: [
      { role: "system", content: "system", name: "sys" },
      { role: "user", content: "hi", name: "bob" },
      {
        role: "user",
        content: [
          { type: "text", text: "look", cache_control: { type: "ephemeral" } },
          { type: "image_url", image_url: { url: "data:image/png;base64,AAAA", detail: "low" }, cache_control: { type: "ephemeral" } },
          { type: "image_url", image_url: { url: "data:image/png;base64,AAAA", detail: "low", cache_control: { type: "ephemeral" } } },
        ],
      },
      {
        role: "assistant",
        content: "ok",
        refusal: null,
        reasoning_content: "thought",
        cache_control: { type: "ephemeral" },
        tool_calls: [{ ...toolCall, cache_control: { type: "ephemeral" }, function: { ...toolCall.function, cache_control: { type: "ephemeral" } } }],
      },
      { role: "tool", tool_call_id: "call-1", content: "result", name: "lookup", extra: "x" },
    ],
    tools: [
      {
        type: "function",
        function: { name: "lookup", description: "d", parameters: { type: "object" }, strict: true },
        cache_control: { type: "ephemeral" },
      },
    ],
  };
  const original = structuredClone(body);
  const prepared = prepareVibeRequest(body);

  assert.deepEqual(prepared.messages[0], { role: "system", content: "system" }, "a system message takes no name");
  assert.deepEqual(prepared.messages[1], { role: "user", content: "hi" }, "a user message takes no name");
  assert.deepEqual(prepared.messages[2].content, [
    { type: "text", text: "look" },
    { type: "image_url", image_url: { url: "data:image/png;base64,AAAA", detail: "low" } },
    { type: "image_url", image_url: { url: "data:image/png;base64,AAAA", detail: "low" } },
  ], "a chunk loses its cache mark and keeps its own fields");
  assert.deepEqual(prepared.messages[3], {
    role: "assistant",
    content: "ok",
    tool_calls: [toolCall],
  }, "refusal, reasoning and cache marks are gone from the assistant message and its tool call");
  assert.deepEqual(prepared.messages[4], {
    role: "tool", tool_call_id: "call-1", content: "result", name: "lookup",
  }, "a tool message keeps its name and loses the rest");
  assert.deepEqual(prepared.tools, [{
    type: "function",
    function: { name: "lookup", description: "d", parameters: { type: "object" }, strict: true },
  }], "a tool definition keeps its schema and loses its cache mark");
  // the input is untouched
  assert.deepEqual(body, original);
});

test("a request Mistral takes as it came is not rewritten", () => {
  const message = { role: "user", content: [{ type: "text", text: "hi" }] };
  const body = { model: "mistral-large-4-0", messages: [message], stream: true };
  const prepared = prepareVibeRequest(body);
  assert.equal(prepared.messages[0], message, "a fitting message is the same object");
  // a message that does not fit is copied, not edited in place
  const marked = { role: "assistant", content: "ok", refusal: null };
  const withMark = { model: "mistral-large-4-0", messages: [marked] };
  prepareVibeRequest(withMark);
  assert.equal(withMark.messages[0], marked);
  assert.equal(marked.refusal, null);
});

test("a role or chunk type Mistral has no schema for is left for Mistral to refuse", () => {
  const body = {
    model: "mistral-large-4-0",
    messages: [
      { role: "developer", content: "instructions", name: "dev" },
      { role: "user", content: [{ type: "redacted_thinking", data: "AAAA", signature: "sig" }] },
    ],
  };
  const prepared = prepareVibeRequest(body);
  assert.deepEqual(prepared.messages[0], { role: "developer", content: "instructions", name: "dev" });
  assert.deepEqual(prepared.messages[1].content, [{ type: "redacted_thinking", data: "AAAA", signature: "sig" }]);
});

test("prepareVibeRequest rides the full CLI attribution block", () => {
  const { metadata } = prepareVibeRequest({
    messages: [{ role: "user", content: "hello" }],
  });
  // what the CLI's TelemetryRequestMetadata carries
  assert.equal(metadata.call_source, "vibe_code");
  assert.equal(metadata.call_type, "main_call");
  assert.equal(metadata.host_kind, "local");
  assert.equal(metadata.agent_entrypoint, "cli");
  assert.equal(metadata.client_name, "vibe_cli");
  // the CLI release the block reports (v3.2.10's __version__)
  assert.equal(metadata.client_version, VIBE_CLI_VERSION);
  assert.equal(metadata.agent_version, VIBE_CLI_VERSION);
  assert.equal(metadata.version, VIBE_CLI_VERSION);
  assert.equal(metadata.terminal_emulator, "unknown");
  assert.match(metadata.message_id, /^message-[0-9a-f]{24}$/);
  assert.ok(metadata.os, "reports the host OS");
  assert.ok(metadata.arch, "reports the host arch");
  assert.equal(metadata.arch, metadata.arch.toLowerCase(), "arch is lower-case");
  // the CLI reports a full UUIDv4 (`vibe --session-id UUID`), not a prefixed hex id
  assert.match(
    metadata.session_id,
    /^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/
  );
  assert.equal(metadata.session_id, metadata.session_id.toLowerCase());
});

test("prepareVibeRequest preserves caller terminal_emulator/message_id and sets parallel_tool_calls", () => {
  const withTools = prepareVibeRequest({
    messages: [{ role: "user", content: "hi" }],
    metadata: { terminal_emulator: "iterm2", message_id: "message-custom" },
    tools: [{ type: "function", function: { name: "read", parameters: {} } }],
  });
  assert.equal(withTools.metadata.terminal_emulator, "iterm2");
  assert.equal(withTools.metadata.message_id, "message-custom");
  assert.equal(withTools.parallel_tool_calls, true);

  const explicitFalse = prepareVibeRequest({
    messages: [{ role: "user", content: "hi" }],
    tools: [{ type: "function", function: { name: "read", parameters: {} } }],
    parallel_tool_calls: false,
  });
  assert.equal(explicitFalse.parallel_tool_calls, false);

  const noTools = prepareVibeRequest({
    messages: [{ role: "user", content: "hi" }],
  });
  assert.equal(noTools.parallel_tool_calls, undefined);
});

test("the attribution block's version can be pinned to an older CLI", () => {
  const { metadata } = prepareVibeRequest(
    { messages: [{ role: "user", content: "hello" }] },
    { version: "3.1.5" }
  );
  assert.equal(metadata.version, "3.1.5");
  assert.equal(metadata.agent_version, "3.1.5");
  assert.equal(metadata.client_version, "3.1.5");
});

test("hostFacts reports the runtime's OS, architecture, and release", () => {
  const facts = hostFacts();
  assert.equal(facts.os, process.platform === "win32" ? "windows" : process.platform);
  const arch = (os.machine?.() || process.arch).toLowerCase();
  const linuxNames = { arm64: "aarch64", x64: "x86_64", ia32: "i686" };
  assert.equal(facts.arch, process.platform === "linux" ? (linuxNames[arch] ?? arch) : arch);
  if (process.platform === "linux" || process.platform === "darwin") {
    assert.ok(facts.os_version);
  } else {
    assert.equal(facts.os_version, os.release());
  }
});

test("parseMacProductVersion reads ProductVersion from SystemVersion.plist", () => {
  const plist = `<?xml version="1.0" encoding="UTF-8"?>
<plist version="1.0">
<dict>
  <key>ProductName</key>
  <string>macOS</string>
  <key>ProductVersion</key>
  <string>15.4.1</string>
</dict>
</plist>`;
  assert.equal(parseMacProductVersion(plist), "15.4.1");
  assert.equal(parseMacProductVersion("<dict></dict>"), null);
});

test("isAutoVibeVersion only enables auto mode for explicit auto/latest values", () => {
  assert.equal(isAutoVibeVersion(undefined), false);
  assert.equal(isAutoVibeVersion(null), false);
  assert.equal(isAutoVibeVersion(""), false);
  assert.equal(isAutoVibeVersion("3.2.9"), false);
  assert.equal(isAutoVibeVersion("auto"), true);
  assert.equal(isAutoVibeVersion("LATEST"), true);
});

test("fetchLatestVibeVersion reads GitHub redirect and falls back to PyPI", async () => {
  const fromGithub = await fetchLatestVibeVersion({
    fetchImpl: async () => ({
      status: 302,
      headers: new Headers({
        location: "https://github.com/mistralai/mistral-vibe/releases/tag/v3.3.0",
      }),
    }),
  });
  assert.equal(fromGithub, "3.3.0");

  const calls = [];
  const fromPypi = await fetchLatestVibeVersion({
    fetchImpl: async (url) => {
      calls.push(url);
      if (url.includes("github.com")) throw new Error("network down");
      return {
        ok: true,
        json: async () => ({ info: { version: "3.3.1" } }),
      };
    },
  });
  assert.equal(fromPypi, "3.3.1");
  assert.equal(calls.length, 2);

  const failed = await fetchLatestVibeVersion({
    fetchImpl: async () => {
      throw new Error("offline");
    },
  });
  assert.equal(failed, null);
});

test("createVibeVersionResolver respects pins and caches auto-fetched versions", async () => {
  let fetches = 0;
  const defaultPinned = createVibeVersionResolver({
    fallback: "3.2.9",
    fetchVersion: async () => {
      fetches++;
      return "3.3.0";
    },
  });
  assert.equal(defaultPinned.pinned, true);
  assert.equal(defaultPinned.resolve(), "3.2.9");
  assert.equal(await defaultPinned.refresh(), "3.2.9");
  assert.equal(fetches, 0);

  const pinned = createVibeVersionResolver({
    version: "3.2.4",
    fetchVersion: async () => {
      fetches++;
      return "3.3.0";
    },
  });
  assert.equal(pinned.pinned, true);
  assert.equal(pinned.resolve(), "3.2.4");
  assert.equal(await pinned.refresh(), "3.2.4");
  assert.equal(fetches, 0);

  let clock = 1_000;
  let remote = "3.3.0";
  const auto = createVibeVersionResolver({
    version: "auto",
    fallback: "3.2.0",
    ttlMs: 1_000,
    retryMs: 500,
    now: () => clock,
    fetchVersion: async () => {
      fetches++;
      return remote;
    },
  });
  assert.equal(auto.pinned, false);
  assert.equal(auto.resolve(), "3.2.0"); // returns fallback synchronously, refreshes in bg
  await auto.refresh();
  assert.equal(fetches, 1);
  assert.equal(auto.resolve(), "3.3.0"); // cached inside TTL
  assert.equal(fetches, 1);
  clock += 1_500;
  remote = "3.3.2";
  await auto.refresh();
  assert.equal(auto.resolve(), "3.3.2");
  assert.equal(fetches, 2);
});

test("parseOsReleaseVersion prefers VERSION_ID, falls back to VERSION, and handles quotes", () => {
  assert.equal(
    parseOsReleaseVersion('# comment\nNAME="Debian"\nVERSION_ID="13"\nVERSION="13 (trixie)"\n'),
    "13"
  );
  assert.equal(
    parseOsReleaseVersion("VERSION='24.04 LTS'\n"),
    "24.04 LTS"
  );
  assert.equal(
    parseOsReleaseVersion('VERSION_ID="13\\"beta"\n'),
    '13"beta'
  );
  assert.equal(parseOsReleaseVersion('NAME="Arch Linux"\n'), null);
});

test("the block reports a caller-chosen session id", () => {
  const { metadata } = prepareVibeRequest(
    { messages: [{ role: "user", content: "hello" }] },
    { sessionId: "0f2a4c11-9d17-4f6e-8a11-2c6d3f0c9b44" }
  );
  assert.equal(metadata.session_id, "0f2a4c11-9d17-4f6e-8a11-2c6d3f0c9b44");
  // and vibeSessionId answers the same shape on its own (v4 layout: version 4)
  assert.match(
    vibeSessionId({ messages: [{ role: "user", content: "hello" }] }),
    /^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/
  );
});

test("the session id is stable across requests of one conversation", () => {
  const conversation = [
    { role: "user", content: "the first question" },
    { role: "assistant", content: "an answer" },
    { role: "user", content: "a follow-up" },
  ];
  const a = prepareVibeRequest({ messages: conversation }).metadata.session_id;
  const b = prepareVibeRequest({ messages: conversation.slice(0, 1) }).metadata.session_id;
  assert.equal(a, b, "same opening message, same session");
  const other = prepareVibeRequest({
    messages: [{ role: "user", content: "a different question" }],
  }).metadata.session_id;
  assert.notEqual(a, other, "another conversation gets another session");
});

test("prepareVibeRequest keeps explicit caller metadata field by field", () => {
  const { metadata } = prepareVibeRequest({
    messages: [{ role: "user", content: "hi" }],
    metadata: { call_source: "custom", session_id: "my-session", call_type: "secondary_call" },
  });
  assert.equal(metadata.call_source, "custom", "an explicit call source wins");
  assert.equal(metadata.session_id, "my-session", "an explicit session wins");
  assert.equal(metadata.call_type, "secondary_call");
  // fields the caller left out still get the attribution
  assert.equal(metadata.host_kind, "local");
  assert.equal(metadata.client_name, "vibe_cli");
});

test("prepareVibeRequest rejects malformed metadata", () => {
  for (const metadata of ["invalid", 1, true, []]) {
    assert.throws(() => prepareVibeRequest({ metadata }), /metadata must/);
  }
});

/* ---------------- images per request ---------------- */

const image = (id) => ({ type: "image_url", image_url: { url: `data:image/png;base64,${id}` } });
const images = (n, prefix = "") =>
  Array.from({ length: n }, (_, i) => image(`${prefix}${i}`));

test("capRequestImages keeps the newest images and replaces the older ones", () => {
  const body = {
    model: "deepseek-v4-1-flash-1017",
    messages: [{ role: "user", content: [{ type: "text", text: "look" }, ...images(30)] }],
  };
  const { body: capped, dropped } = capRequestImages(body, 20);
  assert.equal(dropped, 10);
  const content = capped.messages[0].content;
  assert.equal(content.length, 31, "every block keeps its place");
  // the first 10 became the note, the last 20 stay images
  for (const part of content.slice(1, 11)) {
    assert.deepEqual(part, { type: "text", text: droppedImageNote(20) });
  }
  for (const part of content.slice(11)) assert.equal(part.type, "image_url");
  // newest kept: the last image id is still there, and the newest 20 are 10–29
  assert.equal(content.at(-1).image_url.url, image("29").image_url.url);
  assert.equal(content[11].image_url.url, image("10").image_url.url);
  // the input is untouched
  assert.equal(body.messages[0].content.filter((p) => p.type === "image_url").length, 30);
});

test("capRequestImages counts across messages, oldest first", () => {
  const body = {
    messages: [
      { role: "user", content: images(12, "a") },
      { role: "assistant", content: "ok" },
      { role: "user", content: images(9, "b") },
    ],
  };
  const { body: capped, dropped } = capRequestImages(body, 20);
  assert.equal(dropped, 1);
  // the oldest message loses the one over the line; the newest keeps all 9
  assert.equal(capped.messages[0].content.filter((p) => p.type === "image_url").length, 11);
  assert.deepEqual(capped.messages[0].content[0], { type: "text", text: droppedImageNote(20) });
  assert.equal(capped.messages[2].content.filter((p) => p.type === "image_url").length, 9);
});

test("capRequestImages leaves a request at or under the limit untouched", () => {
  const body = { messages: [{ role: "user", content: images(20) }] };
  const { body: capped, dropped } = capRequestImages(body, 20);
  assert.equal(dropped, 0);
  assert.equal(capped, body, "the same object comes back");
});

test("capRequestImages does nothing when the cap is off", () => {
  const body = { messages: [{ role: "user", content: images(30) }] };
  assert.equal(capRequestImages(body, 0).dropped, 0);
  assert.equal(capRequestImages(body, -1).dropped, 0);
});

test("the note is the CLI's own wording, verbatim", () => {
  // mistral-vibe adapters/mistral.py: _DROPPED_IMAGE_TEXT
  assert.equal(
    droppedImageNote(8),
    "[Image removed: only the 8 most recent images are sent]"
  );
  assert.equal(
    droppedImageNote(20),
    "[Image removed: only the 20 most recent images are sent]"
  );
});

test("a user's own per-model table wins over the measured one", () => {
  const overrides = { "deepseek-v4-1-flash-1017": 16, "mistral-large-4-0": 0, "brand-new": 12 };
  assert.equal(imageLimitFor("deepseek-v4-1-flash-1017", { defaultLimit: 20, overrides }), 16);
  // 0 pins a model as uncapped, even one that was measured
  assert.equal(imageLimitFor("mistral-large-4-0", { defaultLimit: 20, overrides }), 0);
  // a model nobody measured can still be given a count
  assert.equal(imageLimitFor("brand-new", { defaultLimit: 20, overrides }), 12);
  // and one the table knows, with no override, keeps its measured ceiling
  assert.equal(imageLimitFor("mistral-medium-latest", { defaultLimit: 20, overrides }), 8);
});

test("parseImageLimits reads the per-model JSON and ignores what it cannot use", () => {
  assert.deepEqual(parseImageLimits('{"deepseek-v4-1-flash-1017":16}'), {
    "deepseek-v4-1-flash-1017": 16,
  });
  // numbers as strings are taken; bad values and bad shapes are dropped
  assert.deepEqual(parseImageLimits({ a: "20", b: -1, c: "x", "": 5 }), { a: 20 });
  // nothing useful reads as no table at all
  assert.equal(parseImageLimits(undefined), undefined);
  assert.equal(parseImageLimits(""), undefined);
  assert.equal(parseImageLimits("not json"), undefined);
  assert.equal(parseImageLimits("[1,2]"), undefined);
});

test("prepareVibeRequest applies the user's per-model table", () => {
  const capped = prepareVibeRequest(
    { model: "deepseek-v4-1-flash-1017", messages: [{ role: "user", content: images(30) }] },
    { maxImages: 20, imageLimitOverrides: { "deepseek-v4-1-flash-1017": 12 } }
  );
  assert.equal(
    capped.messages[0].content.filter((p) => p.type === "image_url").length,
    12
  );
});

test("loadConfig reads VIBE_MAX_IMAGES and VIBE_IMAGE_LIMITS", () => {
  const config = loadConfig({ VIBE_MAX_IMAGES: "20", VIBE_IMAGE_LIMITS: '{"a":3}' });
  assert.equal(config.maxImages, 20);
  assert.deepEqual(config.imageLimitOverrides, { a: 3 });
  const off = loadConfig({ VIBE_MAX_IMAGES: "off" });
  assert.equal(off.maxImages, 0);
  assert.equal(off.imageLimitOverrides, undefined);
});

test("the per-model ceiling is what the live API measured", () => {
  // measured 2026-12: first count that answers 400, read from its message
  assert.equal(MODEL_IMAGE_LIMITS["deepseek-v4-1-flash-1017"], 20);
  assert.equal(MODEL_IMAGE_LIMITS["mistral-medium-latest"], 8);
  assert.equal(MODEL_IMAGE_LIMITS["mistral-vibe-cli-latest"], 8);
  assert.equal(MODEL_IMAGE_LIMITS["mistral-vibe-cli-fast"], 8);
  assert.equal(MODEL_IMAGE_LIMITS["mistral-large-4-0"], 100);
  assert.equal(MODEL_IMAGE_LIMITS["zai-glm-5-3-flash"], 100);
  assert.equal(MODEL_IMAGE_LIMITS["zai-glm-5-3-flash-vibe-free"], 100);
  // GLM 5.3 takes no image at all, so it carries no ceiling
  assert.equal(MODEL_IMAGE_LIMITS["zai-glm-5-3"], undefined);

  // an unmeasured model falls back to the configured default
  assert.equal(imageLimitFor("brand-new", { defaultLimit: 20 }), 20);
  // a measured one wins over it
  assert.equal(imageLimitFor("deepseek-v4-1-flash-1017", { defaultLimit: 50 }), 20);
  // and the switch being off means no ceiling at all
  assert.equal(imageLimitFor("deepseek-v4-1-flash-1017", { defaultLimit: 0 }), 0);
});

test("prepareVibeRequest applies the model's own ceiling when the cap is on", () => {
  const deepseek = prepareVibeRequest(
    { model: "deepseek-v4-1-flash-1017", messages: [{ role: "user", content: images(30) }] },
    { maxImages: 20 }
  );
  assert.equal(
    deepseek.messages[0].content.filter((p) => p.type === "image_url").length,
    20,
    "DeepSeek stops at 20, not the default"
  );

  const medium = prepareVibeRequest(
    { model: "mistral-medium-latest", messages: [{ role: "user", content: images(30) }] },
    { maxImages: 20 }
  );
  assert.equal(
    medium.messages[0].content.filter((p) => p.type === "image_url").length,
    8,
    "Medium 3.5 stops at 8"
  );

  const off = prepareVibeRequest(
    { model: "deepseek-v4-1-flash-1017", messages: [{ role: "user", content: images(30) }] },
    {}
  );
  assert.equal(
    off.messages[0].content.filter((p) => p.type === "image_url").length,
    30,
    "off by default: every image is sent"
  );
});

test("isStreamBody detects stream:true", () => {
  assert.equal(isStreamBody('{"stream":true}'), true);
  assert.equal(isStreamBody('{"stream": true }'), true);
  assert.equal(isStreamBody('{"stream":false}'), false);
  assert.equal(isStreamBody('{"messages":[]}'), false);
  assert.equal(isStreamBody(undefined), false);
  assert.equal(isStreamBody('{"stream":false,"example":{"stream":true}}'), false);
  assert.equal(isStreamBody('{"stream":true'), false);
  assert.equal(isStreamBody({ stream: true }), true);
  assert.equal(isStreamBody({ stream: "true" }), false);
});

test("sanitizeHeaders keeps only the official client fingerprint", () => {
  const incoming = {
    host: "127.0.0.1:8317",
    "user-agent": "claude-cli/2.0.1 (external, cli)",
    "x-stainless-lang": "js",
    "x-stainless-package-version": "1.2.3",
    "x-stainless-runtime": "node",
    "x-title": "Claude Code",
    "http-referer": "https://claude.ai/code",
    origin: "https://claude.ai",
    "x-api-key": "sk-ant-placeholder",
    "anthropic-version": "2023-06-01",
    "content-type": "application/json",
    accept: "text/event-stream",
    cookie: "session=abc",
    "content-length": "42",
    "accept-encoding": "gzip, br",
  };

  const headers = sanitizeHeaders(incoming, { apiKey: "vibe-key-123" });

  assert.equal(headers.get("authorization"), "Bearer vibe-key-123");
  assert.equal(headers.get("user-agent"), VIBE_SDK_USER_AGENT);
  assert.equal(headers.get("user-agent"), `mistral-client-python/Mistral-Vibe/${VIBE_CLI_VERSION}`);
  assert.equal(headers.get("content-type"), "application/json");
  assert.equal(headers.get("accept"), "text/event-stream");
  assert.equal(headers.get("accept-encoding"), VIBE_ACCEPT_ENCODING);

  // nothing that names the harness survives
  for (const name of [
    "host",
    "x-stainless-lang",
    "x-stainless-package-version",
    "x-stainless-runtime",
    "x-title",
    "http-referer",
    "referer",
    "origin",
    "x-api-key",
    "anthropic-version",
    "cookie",
    "content-length",
  ]) {
    assert.equal(headers.has(name), false, `${name} must be stripped`);
  }
});

test("sanitizeHeaders sets versioned UA, x-affinity, and httpx2 platform headers", () => {
  const chat = sanitizeHeaders({}, {
    apiKey: "k",
    version: "3.2.8",
    affinityId: "0f2a4c11-9d17-4f6e-8a11-2c6d3f0c9b44",
    body: '{"stream":true}',
  });
  assert.equal(chat.get("user-agent"), vibeUserAgent("3.2.8"));
  assert.equal(chat.get("x-affinity"), "0f2a4c11-9d17-4f6e-8a11-2c6d3f0c9b44");
  assert.equal(chat.get("accept-encoding"), VIBE_ACCEPT_ENCODING);

  const platform = sanitizeHeaders(
    { "content-type": "application/json", accept: "application/json" },
    { apiKey: "k", userAgent: "chat-override/1.0", platform: true }
  );
  assert.equal(platform.get("user-agent"), VIBE_HTTPX_USER_AGENT);
  assert.equal(platform.get("accept"), "application/json");
  assert.equal(platform.has("content-type"), false);
  assert.equal(platform.get("accept-encoding"), VIBE_ACCEPT_ENCODING);

  const platformCustom = sanitizeHeaders(null, {
    apiKey: "k",
    platform: true,
    platformUserAgent: "custom-httpx/9.0",
  });
  assert.equal(platformCustom.get("user-agent"), "custom-httpx/9.0");
  assert.equal(platformCustom.get("accept"), "*/*");
  assert.equal(platformCustom.has("content-type"), false);

  const modelsGet = sanitizeHeaders(null, { apiKey: "k", method: "GET", version: "3.2.9" });
  assert.equal(modelsGet.get("user-agent"), vibeUserAgent("3.2.9"));
  assert.equal(modelsGet.get("accept"), "*/*");
  assert.equal(modelsGet.has("content-type"), false);

  const headHeaders = sanitizeHeaders(null, { apiKey: "k", method: "HEAD" });
  assert.equal(headHeaders.get("accept"), "*/*");
  assert.equal(headHeaders.has("content-type"), false);

  const deleteHeaders = sanitizeHeaders(null, { apiKey: "k", method: "DELETE" });
  assert.equal(deleteHeaders.get("accept"), "*/*");
  assert.equal(deleteHeaders.has("content-type"), false);
});

test("sanitizeHeaders picks Accept from the body when the client sent none", () => {
  const streamHeaders = sanitizeHeaders({}, { apiKey: "k", body: '{"stream":true}' });
  assert.equal(streamHeaders.get("accept"), "text/event-stream");

  const jsonHeaders = sanitizeHeaders({}, { apiKey: "k", body: '{"stream":false}' });
  assert.equal(jsonHeaders.get("accept"), "application/json");
});

test("sanitizeHeaders applies overrides and extra headers", () => {
  const headers = sanitizeHeaders({}, {
    apiKey: "k",
    userAgent: "custom-agent/1.0",
    extraHeaders: { origin: "https://chat.mistral.ai" },
  });
  assert.equal(headers.get("user-agent"), "custom-agent/1.0");
  assert.equal(headers.get("origin"), "https://chat.mistral.ai");
  assert.equal(headers.get("authorization"), "Bearer k");
});

test("sanitizeHeaders accepts Headers instances (the magpie fetch shape)", () => {
  const incoming = new Headers({
    "content-type": "application/json",
    "user-agent": "some-agent/9.9",
    authorization: "Bearer old-key",
  });
  const headers = sanitizeHeaders(incoming, { apiKey: "new-key" });
  assert.equal(headers.get("authorization"), "Bearer new-key");
  assert.equal(headers.get("user-agent"), VIBE_SDK_USER_AGENT);
  assert.equal(headers.get("content-type"), "application/json");
});

test("resolveApiKey prefers the configured key, optionally the client's", () => {
  const clientHeaders = { authorization: "Bearer client-key" };
  assert.equal(resolveApiKey(clientHeaders, { apiKey: "env-key" }), "env-key");
  assert.equal(
    resolveApiKey(clientHeaders, { apiKey: "env-key", allowClientKey: true }),
    "client-key"
  );
  assert.equal(resolveApiKey(clientHeaders, {}), "client-key");
  assert.equal(resolveApiKey({}, {}), null);
  assert.equal(resolveApiKey({ "x-api-key": "ant-key" }, {}), "ant-key");
  assert.equal(resolveApiKey({ authorization: "Basic zm9v" }, {}), null);
});

test("mapModel applies the alias map", () => {
  assert.equal(mapModel("devstral", { devstral: "devstral-small-latest" }), "devstral-small-latest");
  assert.equal(mapModel("mistral-medium-latest", { devstral: "x" }), "mistral-medium-latest");
  assert.equal(mapModel("mistral-medium-latest", undefined), "mistral-medium-latest");
});

test("openAIModelsFromUpstream merges upstream ids with the static catalog", () => {
  const merged = openAIModelsFromUpstream({
    data: [
      { id: "mistral-medium-latest" },
      { id: "some-new-model" },
      { id: "" },
    ],
  });
  assert.equal(merged["mistral-medium-latest"].name, MODELS["mistral-medium-latest"].name);
  assert.equal(merged["some-new-model"].name, "some-new-model");
  assert.equal(merged["some-new-model"].tool_call, true);
  assert.equal(merged[""], undefined);
});

test("vibeCatalogFromUpstream reads the Vibe-surface catalog", async () => {
  const { vibeCatalogFromUpstream } = await import("../src/core.mjs");
  const merged = vibeCatalogFromUpstream({
    models: [
      {
        id: "mistral-medium-latest",
        label: "Mistral Medium 3.5",
        aliases: ["mistral-medium", "mistral-vibe-cli-latest"],
        max_context_length: 262144,
        parameters: { reasoning: ["none", "high"] },
        capabilities: { completion_chat: true, function_calling: true, vision: true },
      },
      { id: "brand-new", label: "Brand New", max_context_length: 999999 },
    ],
  });
  assert.equal(merged["mistral-medium-latest"].name, "Mistral Medium 3.5");
  assert.equal(merged["mistral-medium-latest"].limit.context, 262144);
  assert.deepEqual(merged["mistral-medium-latest"].aliases, [
    "mistral-medium",
    "mistral-vibe-cli-latest",
  ]);
  assert.equal(merged["brand-new"].limit.context, 999999);
});

test("vibeCatalogFromUpstream offers aliases as selectable models", async () => {
  const { vibeCatalogFromUpstream } = await import("../src/core.mjs");
  const merged = vibeCatalogFromUpstream({
    models: [
      {
        id: "mistral-medium-latest",
        label: "Mistral Medium 3.5",
        aliases: ["mistral-medium", "mistral-vibe-cli-latest"],
        max_context_length: 262144,
      },
    ],
  });
  // Mistral accepts the alias as a model value, and it is what the CLI sends
  for (const alias of ["mistral-medium", "mistral-vibe-cli-latest"]) {
    assert.ok(merged[alias], `${alias} is offered`);
    assert.equal(merged[alias].aliasOf, "mistral-medium-latest");
    assert.equal(merged[alias].limit.context, 262144, "inherits the context window");
  }
  // the static catalog's own name for a known alias is kept
  assert.match(merged["mistral-vibe-cli-latest"].name, /Vibe CLI/);
});

test("the catalog ships the Vibe CLI wire names", () => {
  // what the CLI sends: `mistral-large-4-0` is its built-in default since
  // v3.2.0, and its utility calls still name `mistral-vibe-cli-fast`
  assert.equal(MODELS["mistral-large-4-0"].limit.context, 1048576);
  assert.ok(MODELS["mistral-vibe-cli-latest"]);
  assert.ok(MODELS["mistral-vibe-cli-with-tools"]);
  assert.ok(MODELS["mistral-vibe-cli-fast"]);
});

test("loadConfig reads env with sane defaults", () => {
  const config = loadConfig({});
  assert.equal(config.upstreamBase, UPSTREAM_BASE);
  assert.equal(config.userAgent, VIBE_SDK_USER_AGENT);
  assert.equal(config.customUserAgent, undefined);
  assert.equal(config.platformUserAgent, undefined);
  assert.equal(config.vibeVersion, VIBE_CLI_VERSION);
  assert.equal(config.vibeSessionId, null);
  assert.equal(config.apiKey, null);
  assert.equal(config.allowClientKey, false);

  const emptyAndAuto = loadConfig({
    VIBE_USER_AGENT: "",
    VIBE_CLI_VERSION: "auto",
  });
  assert.equal(emptyAndAuto.userAgent, VIBE_SDK_USER_AGENT);
  assert.equal(emptyAndAuto.customUserAgent, undefined);
  assert.equal(emptyAndAuto.vibeVersion, "auto");

  const custom = loadConfig({
    MISTRAL_API_KEY: "k",
    VIBE_USER_AGENT: "ua/1.0",
    VIBE_CLI_VERSION: "3.1.5",
    VIBE_SESSION_ID: "0f2a4c11-9d17-4f6e-8a11-2c6d3f0c9b44",
    VIBE_EXTRA_HEADERS: '{"x-tenant":"acme"}',
    ALLOW_CLIENT_KEY: "1",
    MODEL_MAP: '{"fast":"deepseek-v4-1-flash-1017"}',
  });
  assert.equal(custom.apiKey, "k");
  assert.equal(custom.userAgent, "ua/1.0");
  assert.equal(custom.vibeVersion, "3.1.5");
  assert.equal(custom.vibeSessionId, "0f2a4c11-9d17-4f6e-8a11-2c6d3f0c9b44");
  // an empty override falls back to the tracked release, like VIBE_USER_AGENT
  assert.equal(loadConfig({ VIBE_CLI_VERSION: "" }).vibeVersion, VIBE_CLI_VERSION);
  assert.deepEqual(custom.extraHeaders, { "x-tenant": "acme" });
  assert.equal(custom.allowClientKey, true);
  assert.deepEqual(custom.modelMap, { fast: "deepseek-v4-1-flash-1017" });
});

test("UPSTREAM_BASE points at the official Vibe endpoint", () => {
  assert.equal(UPSTREAM_BASE, "https://api.mistral.ai/v1");
});

/* ------------------------- billing & cost ------------------------- */

test("computeCost follows the Vibe CLI's own formula", async () => {
  const { computeCost } = await import("../src/core.mjs");
  const price = { input: 0.3, cachedInput: 0.007, output: 1.2 }; // DeepSeek V4.1 Flash
  // 1M uncached input, 500k cached input, 100k output
  const cost = computeCost(
    {
      prompt_tokens: 1_500_000,
      completion_tokens: 100_000,
      prompt_tokens_details: { cached_tokens: 500_000 },
    },
    price
  );
  // (1_000_000 * 0.3 + 500_000 * 0.007 + 100_000 * 1.2) / 1e6
  assert.equal(cost, (1_000_000 * 0.3 + 500_000 * 0.007 + 100_000 * 1.2) / 1e6);
});

test("computeCost returns null for models without a published rate", async () => {
  const { computeCost, MODEL_PRICES } = await import("../src/core.mjs");
  assert.equal(computeCost({ prompt_tokens: 10 }, MODEL_PRICES["mistral-medium-latest"]), null);
  assert.equal(MODEL_PRICES["deepseek-v4-1-flash-1017"].input, 0.3);
});

test("accumulateUsage folds usage and tracks cost availability", async () => {
  const { accumulateUsage, emptyUsageRecord } = await import("../src/core.mjs");
  let record = emptyUsageRecord();
  record = accumulateUsage(
    record,
    {
      prompt_tokens: 100,
      completion_tokens: 20,
      prompt_tokens_details: { cached_tokens: 60, cache_write_tokens: 40 },
      completion_tokens_details: { reasoning_tokens: 5 },
    },
    { input: 0.3, cachedInput: 0.007, output: 1.2 }
  );
  assert.equal(record.requests, 1);
  assert.equal(record.input_tokens, 100);
  assert.equal(record.cached_input_tokens, 60);
  assert.equal(record.cache_write_tokens, 40);
  assert.equal(record.reasoning_tokens, 5);
  assert.equal(record.cost_known, true);
  assert.ok(record.cost_usd > 0);

  record = accumulateUsage(record, { prompt_tokens: 1 }, null);
  assert.equal(record.requests, 2);
  assert.equal(record.cost_known, false);
});

test("extractUsage reads the final chunk of an SSE buffer", async () => {
  const { extractUsage } = await import("../src/core.mjs");
  const sse =
    'data: {"choices":[{"delta":{"content":"hi"}}]}\n\n' +
    'data: {"choices":[{"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":10,"completion_tokens":2,"prompt_tokens_details":{"cached_tokens":4}}}\n\n' +
    "data: [DONE]\n\n";
  const found = extractUsage(Buffer.from(sse));
  assert.equal(found.usage.prompt_tokens, 10);
  assert.equal(found.usage.prompt_tokens_details.cached_tokens, 4);
  assert.equal(extractUsage(Buffer.from("data: [DONE]\n\n")), null);
});

test("extractUsage reads a non-streaming JSON body", async () => {
  const { extractUsage } = await import("../src/core.mjs");
  const found = extractUsage(
    JSON.stringify({ model: "m", usage: { prompt_tokens: 7, completion_tokens: 1 } })
  );
  assert.equal(found.usage.prompt_tokens, 7);
  assert.equal(found.model, "m");
});

test("budgetToWindows maps both pools from the live response shape", async () => {
  const { budgetToWindows } = await import("../src/core.mjs");
  // A renewal in the future: a hard-coded date makes this test rot once it
  // passes, since resetSpan only reports a positive remaining time.
  const resetAt = new Date(Date.now() + 7 * 24 * 60 * 60 * 1000).toISOString();
  const windows = budgetToWindows({
    vibe_budget: {
      usage_percentage: 13.916714140666667,
      initial_budget: 300.0,
      currency: "USD",
      reset_at: resetAt,
      payg_enabled: false,
    },
    api_budget: {
      usage_percentage: 0.9228938266666666,
      initial_budget: 30.0,
      currency: "USD",
      reset_at: resetAt,
      payg_enabled: false,
    },
  });
  assert.equal(windows.length, 2);
  const [vibe, api] = windows;
  assert.equal(vibe.name, "Vibe Code");
  assert.equal(vibe.limit, 300);
  assert.equal(vibe.amount, 41.75);
  assert.equal(vibe.unit, "USD");
  assert.equal(vibe.resetsAt, resetAt);
  assert.ok(vibe.span > 0);
  assert.equal(api.name, "API");
  assert.equal(api.limit, 30);
  assert.equal(api.amount, 0.28);
});

test("budgetToWindows aside marks the pool that does not count", async () => {
  const { budgetToWindows } = await import("../src/core.mjs");
  const budget = {
    vibe_budget: { usage_percentage: 10, initial_budget: 300, currency: "USD" },
    api_budget: { usage_percentage: 1, initial_budget: 30, currency: "USD" },
  };
  const vibeFirst = budgetToWindows(budget, "vibe_budget");
  assert.equal(vibeFirst[0].aside, false);
  assert.equal(vibeFirst[1].aside, true);
  const apiFirst = budgetToWindows(budget, "api_budget");
  assert.equal(apiFirst[0].aside, true);
  assert.equal(apiFirst[1].aside, false);
  const all = budgetToWindows(budget, "all");
  assert.equal(all[0].aside, false);
  assert.equal(all[1].aside, false);
  const none = budgetToWindows(budget, "none");
  assert.equal(none[0].aside, true, "standby: nothing counts");
  assert.equal(none[1].aside, true);
});

test("identifyKey reads the plan_type the whoami endpoint reports", async () => {
  const { identifyKey } = await import("../src/core.mjs");
  for (const [planType, want] of [
    ["CHAT", "vibe"],
    ["API", "api"],
  ]) {
    const upstream = http.createServer((req, res) => {
      req.resume();
      req.on("end", () => {
        assert.equal(req.url, "/api/vibe/whoami");
        res.writeHead(200, { "content-type": "application/json" });
        res.end(JSON.stringify({ plan_type: planType, plan_name: "INDIVIDUAL" }));
      });
    });
    await new Promise((r) => upstream.listen(0, "127.0.0.1", r));
    try {
      const info = await identifyKey("k", {
        consoleBase: `http://127.0.0.1:${upstream.address().port}`,
      });
      assert.equal(info.keyType, want);
      assert.equal(info.planType, planType);
      assert.equal(info.planName, "INDIVIDUAL");
    } finally {
      upstream.close();
    }
  }
});

test("identifyKey retries a dropped connection, not an answer", async () => {
  const { identifyKey } = await import("../src/core.mjs");
  let calls = 0;
  // The first connection is destroyed before any response — what a lost
  // keep-alive race looks like to fetch.
  const upstream = http.createServer((req, res) => {
    req.resume();
    req.on("end", () => {
      calls += 1;
      if (calls === 1) {
        req.socket.destroy();
        return;
      }
      res.writeHead(200, { "content-type": "application/json" });
      res.end(JSON.stringify({ plan_type: "CHAT", plan_name: "FREE" }));
    });
  });
  await new Promise((r) => upstream.listen(0, "127.0.0.1", r));
  try {
    const info = await identifyKey("k", {
      consoleBase: `http://127.0.0.1:${upstream.address().port}`,
    });
    assert.equal(calls, 2, "the transport error is retried once");
    assert.equal(info.keyType, "vibe");
  } finally {
    upstream.close();
  }

  // An HTTP answer is final: a refused key is asked once and reported as is.
  let refused = 0;
  const denying = http.createServer((req, res) => {
    req.resume();
    req.on("end", () => {
      refused += 1;
      res.writeHead(401, { "content-type": "application/json" });
      res.end(JSON.stringify({ detail: "Invalid API Key" }));
    });
  });
  await new Promise((r) => denying.listen(0, "127.0.0.1", r));
  try {
    const info = await identifyKey("k", {
      consoleBase: `http://127.0.0.1:${denying.address().port}`,
    });
    assert.equal(refused, 1, "an answer is not retried");
    assert.equal(info.status, 401);
  } finally {
    denying.close();
  }
});

test("identifyKey reports a refused key and an unreachable console", async () => {
  const { identifyKey } = await import("../src/core.mjs");
  const refused = http.createServer((req, res) => {
    req.resume();
    req.on("end", () => {
      res.writeHead(401);
      res.end();
    });
  });
  await new Promise((r) => refused.listen(0, "127.0.0.1", r));
  try {
    const bad = await identifyKey("k", {
      consoleBase: `http://127.0.0.1:${refused.address().port}`,
    });
    assert.equal(bad.keyType, "unknown");
    assert.equal(bad.status, 401);
  } finally {
    refused.close();
  }
  const down = await identifyKey("k", { consoleBase: "http://127.0.0.1:1" });
  assert.equal(down.keyType, "unknown");
  assert.equal(down.status, undefined);
});

test("fetchBilling reads both endpoints and tolerates failures", async () => {
  const { fetchBilling } = await import("../src/core.mjs");
  const upstream = http.createServer((req, res) => {
    req.resume();
    req.on("end", () => {
      if (req.url === "/v1/billing/subscription") {
        res.writeHead(200, { "content-type": "application/json" });
        res.end(JSON.stringify({ plan_name: "INDIVIDUAL", vibe_payg_enabled: false }));
        return;
      }
      if (req.url === "/v1/billing/budget") {
        res.writeHead(200, { "content-type": "application/json" });
        res.end(
          JSON.stringify({
            vibe_budget: { usage_percentage: 5, initial_budget: 300, currency: "USD" },
          })
        );
        return;
      }
      res.writeHead(404);
      res.end();
    });
  });
  await new Promise((r) => upstream.listen(0, "127.0.0.1", r));

  try {
    const billing = await fetchBilling("k", {
      upstreamBase: `http://127.0.0.1:${upstream.address().port}/v1`,
    });
    assert.equal(billing.subscription.plan_name, "INDIVIDUAL");
    assert.equal(billing.budget.vibe_budget.initial_budget, 300);

    // a dead upstream degrades to nulls instead of throwing
    const dead = await fetchBilling("k", { upstreamBase: "http://127.0.0.1:1/v1" });
    assert.deepEqual(dead, { subscription: null, budget: null });
  } finally {
    upstream.close();
  }
});
