// Staged ramp 50 -> 500 -> 1000 virtual users against POST /query.
//
//   k6 run -e BASE_URL=https://<app>.azurecontainerapps.io tests/load/k6_stress_test.js
//
// Environment:
//   BASE_URL       target (default http://localhost:8000)
//   STAGE_SCALE    multiplies every stage duration; 1 = full run (~4 min), 0.25 = quick check
//   THINK_TIME     seconds each user waits between requests (default 1)
//   UNIQUE_RATIO   share of requests made unique so they miss the semantic cache (default 0.3)
//   SUMMARY_PATH   where to write the JSON summary (default tests/load/results/k6_summary.json)
//
// A 503 is the SRE agent shedding load, which is expected behaviour under a spike. It is
// counted separately (shed_responses) and is NOT an error. Latency is judged on answered
// requests only (answered_duration): shed responses are fast and would flatter the p95.
import http from 'k6/http';
import { check, sleep } from 'k6';
import { Counter, Rate, Trend } from 'k6/metrics';

const BASE = __ENV.BASE_URL || 'http://localhost:8000';
const SCALE = Number(__ENV.STAGE_SCALE || 1);
const THINK = Number(__ENV.THINK_TIME || 1);
const UNIQUE = Number(__ENV.UNIQUE_RATIO || 0.3);

const answeredDuration = new Trend('answered_duration', true);
const realErrors = new Rate('real_errors');
const shed = new Counter('shed_responses');
const answered = new Counter('answered_responses');

const seconds = (s) => `${Math.max(1, Math.round(s * SCALE))}s`;
export const options = {
  stages: [
    { duration: seconds(30), target: 50 },
    { duration: seconds(60), target: 500 },
    { duration: seconds(60), target: 1000 },
    { duration: seconds(60), target: 1000 },
    { duration: seconds(30), target: 0 },
  ],
  thresholds: {
    answered_duration: ['p(95)<2500'],
    real_errors: ['rate<0.01'],
  },
};

http.setResponseCallback(http.expectedStatuses(200, 503));

const QUESTIONS = [
  'Which drugs interact with Zorvex?',
  'Which drugs interact with Lumarin?',
  'Which drugs interact with Quennix?',
  'In which conditions is Brelvan contraindicated?',
  'In which conditions is Zorvex contraindicated?',
  'Does any drug that interacts with Zorvex require prior authorization, and under which rule?',
  'Does any drug that interacts with Maridol require prior authorization, and under which rule?',
  'Which prior authorization rule applies to Veltora?',
  'Which enzyme does Quennix inhibit?',
  'Is Maridol covered under a formulary tier policy?',
];

export default function () {
  let question = QUESTIONS[Math.floor(Math.random() * QUESTIONS.length)];
  if (Math.random() < UNIQUE) {
    question += ` Reference ${__VU} ${__ITER} ${Math.floor(Math.random() * 1e6)}.`;
  }
  const res = http.post(`${BASE}/query`, JSON.stringify({ question }), {
    headers: { 'Content-Type': 'application/json' },
    tags: { name: 'POST /query' },
  });

  if (res.status === 503) {
    shed.add(1);
    realErrors.add(false);
  } else {
    let ok = res.status === 200;
    if (ok) {
      try { ok = res.json('outcome') === 'answered' && res.json('answer').length > 0; } catch (e) { ok = false; }
    }
    check(res, { 'answered with 200': () => ok });
    realErrors.add(!ok);
    if (ok) { answered.add(1); answeredDuration.add(res.timings.duration); }
  }
  sleep(THINK);
}

export function teardown() {
  // Evidence of what the SRE agent did during the run.
  const m = http.get(`${BASE}/metrics`);
  if (m.status === 200) {
    const sre = m.json('sre');
    console.log(`SRE state=${sre.state} alerts=${JSON.stringify(sre.alerts)} summary=${JSON.stringify(m.json('summary'))}`);
  }
}

export function handleSummary(data) {
  const path = __ENV.SUMMARY_PATH || 'tests/load/results/k6_summary.json';
  return { [path]: JSON.stringify(data, null, 2) };
}
