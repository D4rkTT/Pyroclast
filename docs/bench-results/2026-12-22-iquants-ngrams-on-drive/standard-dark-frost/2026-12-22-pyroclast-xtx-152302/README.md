# Pyroclast benchmark — 2026-12-22

Protocol `pyroclast-bench-v1` (complete run, 47 s of requests), AMD Radeon RX 7900 XTX, AMD Ryzen 9 7950X3D, Linux 7.0.0-48-generic. Model: `Qwen4-Dark-Frost-35B-RCO-Imatrix-IQ3_XXS`. 10240 of 10240 experts in VRAM at start, context 524,288. Server already warm (expert cache enabled); loopback, concurrency 1, greedy (temperature 0), seeds 1-3, 512-token cap.

| Case | Prompt tokens | Read tok/s (median, min-max) | Decode tok/s (median, min-max) | TTFT s (median) | Capped | n |
| --- | ---: | --- | --- | ---: | ---: | ---: |
| short | 54 | 211.7 (184.4-596.0) | 247.2 (241.5-251.7) | 0.27 (0.10-0.30) | 2 | 3 |
| prompt-4k | 5552 | 6186.1 (6183.3-6187.5) | 227.9 (215.0-231.5) | 0.91 (0.91-0.91) | 3 | 3 |
| prompt-16k | 22197 | 6038.0 (6029.7-6051.4) | 219.1 (207.7-221.3) | 3.69 (3.68-3.70) | 3 | 3 |

Sanity checks: 9/12 (instruction 3/4, retrieval 2/4, tool_call 4/4).

- `sanity-I1`: pass
- `sanity-I2`: FAIL — answer is not one JSON value: Expecting value: line 1 column 1 (char 0)
- `sanity-I3`: pass
- `sanity-I4`: pass
- `sanity-R1`: pass
- `sanity-R2`: FAIL — expected 'BASALT-118', got 'The storage_label is **BASALT-118**.'
- `sanity-R3`: pass
- `sanity-R4`: FAIL — answer is not one JSON value: Expecting value: line 1 column 1 (char 0)
- `sanity-T1`: pass
- `sanity-T2`: pass
- `sanity-T3`: pass
- `sanity-T4`: pass

Rates are the server's own: prompt reads `prompt_n/prompt_ms` (freshly read tokens only), decode `(predicted_n-1)/predicted_ms`. Raw per-request records: `results.json`; answers: `outputs.jsonl`.
