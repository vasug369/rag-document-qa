// k6 load test for the multi-tenant API.
//
//   k6 run -e BASE_URL=http://localhost:8000 -e API_KEY=rdq_... loadtest/ask_stream.js
//
// Two scenarios run together:
//   search  — retrieval only (pgvector + BM25), no LLM; isolates our own latency
//   stream  — full RAG answer over SSE; records time-to-first-token
//
// k6 buffers the whole SSE body, so client-side it can only see time to first
// *byte*, which here is the `sources` event (retrieval). Time to first *token*
// is read from the `done` event, where the server reports ttft_ms measured from
// request arrival to the first token leaving. Both are recorded.
//
// The thresholds encode the targets; a run that misses them exits non-zero.

import http from "k6/http";
import { check } from "k6";
import { Trend, Rate } from "k6/metrics";

const BASE_URL = __ENV.BASE_URL || "http://localhost:8000";
const API_KEY = __ENV.API_KEY;
if (!API_KEY) throw new Error("set -e API_KEY=<tenant key>");

const ttft = new Trend("ttft_ms", true);
const retrieval = new Trend("retrieval_ms", true);
const rateLimited = new Rate("rate_limited");

const QUESTIONS = [
  "How do I roll back the orders service?",
  "What is a SEV2 incident?",
  "When can an order be cancelled?",
  "How should webhook signatures be verified?",
  "How long are application logs retained?",
  "What does order_not_cancellable mean?",
];

export const options = {
  scenarios: {
    search: {
      executor: "ramping-arrival-rate",
      exec: "search",
      startRate: 5,
      timeUnit: "1s",
      preAllocatedVUs: 20,
      stages: [
        { target: 20, duration: "1m" },
        { target: 20, duration: "2m" },
        { target: 0, duration: "30s" },
      ],
    },
    stream: {
      executor: "constant-vus",
      exec: "stream",
      vus: 10,
      duration: "3m",
    },
  },
  thresholds: {
    "http_req_failed{scenario:search}": ["rate<0.01"],
    "http_req_duration{scenario:search}": ["p(95)<300"],
    ttft_ms: ["p(50)<500", "p(95)<900"],
    rate_limited: ["rate<0.01"],
  },
};

const headers = { "Content-Type": "application/json", "X-API-Key": API_KEY };
const pick = () => QUESTIONS[Math.floor(Math.random() * QUESTIONS.length)];

export function search() {
  const res = http.post(`${BASE_URL}/v1/search`, JSON.stringify({ question: pick(), k: 5 }), { headers });
  rateLimited.add(res.status === 429);
  check(res, { "search 200": (r) => r.status === 200 });
}

function eventData(body, name) {
  const block = body.split("\n\n").find((b) => b.startsWith(`event: ${name}\n`));
  if (!block) return null;
  return JSON.parse(block.split("\ndata: ")[1]);
}

export function stream() {
  const res = http.post(`${BASE_URL}/v1/ask/stream`, JSON.stringify({ question: pick() }), {
    headers,
    timeout: "60s",
  });
  rateLimited.add(res.status === 429);
  if (!check(res, { "stream 200": (r) => r.status === 200 })) return;

  const sources = eventData(res.body, "sources");
  const done = eventData(res.body, "done");
  if (sources && sources.retrieval_ms != null) retrieval.add(sources.retrieval_ms);
  if (done && done.ttft_ms != null) ttft.add(done.ttft_ms);
  check(res, { "stream finished": () => done !== null });
}
