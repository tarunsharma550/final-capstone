# Load tests

Scripts: `k6_stress_test.js` (ramp 50 -> 500 -> 1000 virtual users) and `jmeter_plan.jmx`
(sustained throughput, endurance, and a health/metrics observer). Both send the questions in
`questions.csv` to `POST /query`.

A `503` is the SRE agent shedding load, which is the designed response to a spike. Both tools
treat it as expected and report it separately. Latency is judged on answered (`200`) requests
only, because shed responses are fast and would flatter the percentile.

## Run

```bash
# k6: full run is about 4 minutes. STAGE_SCALE=0.25 gives a 1-minute version with the same peak.
k6 run -e BASE_URL=https://<app>.azurecontainerapps.io tests/load/k6_stress_test.js

# JMeter, non-GUI, from this directory (property defaults are documented in the .jmx header)
cd tests/load && jmeter -n -t jmeter_plan.jmx -l results/jmeter.jtl -e -o results/jmeter_report \
    -Jhost=<app>.azurecontainerapps.io -Jport=443 -Jprotocol=https
python tests/load/summarize_jtl.py tests/load/results/jmeter.jtl
```

## Results recorded here (local, NOT Azure)

Run on one 4-core development machine, one uvicorn process, k6 and JMeter on the same machine
(so they compete with the server for CPU), in-memory cache, no Redis. They show how the app
behaves, not what Azure will deliver.

| run | load | answered p50 / p95 | answered / shed | real errors |
|---|---|---|---|---|
| k6, default `MAX_IN_FLIGHT=100` (`k6_summary.json`) | 1-minute ramp to 1000 VUs | 1757 / 3005 ms | 3050 / 24107 (89% shed) | 0% |
| k6, `MAX_IN_FLIGHT=60` (`k6_summary_max_in_flight_60.json`) | same | 1110 / 1885 ms | 3046 / 25233 (89% shed) | 0% |
| JMeter (`jmeter_summary.json`) | 50 + 10 threads, 30 s | p95 57 ms | 1757 / 0 | 0% |

- With the default limit the k6 `p(95)<2500` threshold **fails** (p95 3005 ms); with a limit of 60 it passes.
- This server answers roughly 50 requests per second here whatever the offered load; at 1000 VUs
  the rest is shed. Passing the latency threshold at 1000 VUs therefore depends on shedding most
  of the traffic, or on running more replicas, which was not tested.
- The JMeter run stayed well under capacity, so it never triggered shedding. Shedding handling in the
  plan was checked separately with the in-flight limit set to 2 (7,099 of 7,472 requests got a 503,
  all recorded as expected, 0 errors); that run is not saved.
- The 1000-VU ramp was compressed to one minute (`STAGE_SCALE=0.25`). The full-length run was not done.
- Not measured: Azure Container Apps autoscaling, Cosmos DB RU/s, Redis hit rate.
