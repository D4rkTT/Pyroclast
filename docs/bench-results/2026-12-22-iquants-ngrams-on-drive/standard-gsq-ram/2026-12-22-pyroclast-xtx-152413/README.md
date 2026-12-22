# Pyroclast benchmark — 2026-12-22

Protocol `pyroclast-bench-v1` (complete run, 46 s of requests), AMD Radeon RX 7900 XTX, AMD Ryzen 9 7950X3D, Linux 7.0.0-48-generic. Model: `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS`. 10240 of 10240 experts in VRAM at start, context 524,288. Server already warm (expert cache enabled); loopback, concurrency 1, greedy (temperature 0), seeds 1-3, 512-token cap.

| Case | Prompt tokens | Read tok/s (median, min-max) | Decode tok/s (median, min-max) | TTFT s (median) | Capped | n |
| --- | ---: | --- | --- | ---: | ---: | ---: |
| short | 56 | 186.5 (182.6-615.4) | 252.7 (238.7-255.4) | 0.31 (0.10-0.32) | 3 | 3 |
| prompt-4k | 5554 | 6224.4 (6220.2-6273.6) | 223.6 (213.0-224.3) | 0.90 (0.90-0.90) | 3 | 3 |
| prompt-16k | 22199 | 6015.3 (5983.9-6096.4) | 220.6 (217.1-227.1) | 3.70 (3.65-3.72) | 3 | 3 |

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
