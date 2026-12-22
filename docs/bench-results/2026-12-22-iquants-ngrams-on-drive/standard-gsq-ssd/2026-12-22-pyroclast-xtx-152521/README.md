# Pyroclast benchmark — 2026-12-22

Protocol `pyroclast-bench-v1` (complete run, 46 s of requests), AMD Radeon RX 7900 XTX, AMD Ryzen 9 7950X3D, Linux 7.0.0-48-generic. Model: `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS`. 10240 of 10240 experts in VRAM at start, context 524,288. Server already warm (expert cache enabled); loopback, concurrency 1, greedy (temperature 0), seeds 1-3, 512-token cap.

| Case | Prompt tokens | Read tok/s (median, min-max) | Decode tok/s (median, min-max) | TTFT s (median) | Capped | n |
| --- | ---: | --- | --- | ---: | ---: | ---: |
| short | 55 | 191.2 (183.2-603.7) | 248.2 (244.5-269.1) | 0.30 (0.10-0.31) | 3 | 3 |
| prompt-4k | 5553 | 6210.0 (6194.1-6231.6) | 222.3 (219.1-223.6) | 0.91 (0.91-0.91) | 3 | 3 |
| prompt-16k | 22198 | 6047.7 (6044.9-6065.0) | 220.6 (213.3-226.2) | 3.69 (3.68-3.69) | 2 | 3 |

Sanity checks: 9/12 (instruction 2/4, retrieval 4/4, tool_call 3/4).

- `sanity-I1`: FAIL — answer is not one JSON value: Expecting value: line 1 column 1 (char 0)
- `sanity-I2`: FAIL — answer is not one JSON value: Expecting value: line 1 column 1 (char 0)
- `sanity-I3`: pass
- `sanity-I4`: pass
- `sanity-R1`: pass
- `sanity-R2`: pass
- `sanity-R3`: pass
- `sanity-R4`: pass
- `sanity-T1`: pass
- `sanity-T2`: pass
- `sanity-T3`: pass
- `sanity-T4`: FAIL — expected exactly 1 tool call, got 0

Rates are the server's own: prompt reads `prompt_n/prompt_ms` (freshly read tokens only), decode `(predicted_n-1)/predicted_ms`. Raw per-request records: `results.json`; answers: `outputs.jsonl`.
