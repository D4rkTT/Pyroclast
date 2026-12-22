# Changelog

Speeds are from an RX 7900 XTX with a Ryzen 9 9950X3D. All numbers: [Versions](README.md#versions).

## Unreleased

- Qwen4 writes 3 to 5% faster, in 4 and in 8 bits: the gates of its mixers read their weights first and are split into smaller pieces. The text stays
  the same.
- NemoChonk writes up to 1% faster: the routed experts start while the block's attention or recurrence is still at work. The text stays the same.
- NemoChonk loads the official MXFP4 file from ggml-org, with the draft head that is built into it. Its 16-bit weights outside the experts are turned into
  Q8_0 while loading, the format they have in the MXFP4_MOE file; the experts stay as they are. By kpolo528491 (#14).
- NemoChonk loads Unsloth's UD-Q4_K_XL file: its eight small F32 matrices are turned into Q8_0, as they are in the MXFP4_MOE file. By noctrex (#12).
- The `timings` of an answer say how many tokens were guessed and how many of them were right (`draft_n`, `draft_n_accepted`), as llama.cpp does. By
  noctrex (#8).
- `/health` answers with code 503 while the model loads, so llama-swap waits for it. The body still names engine and model. By noctrex (#10).
- Proxies on this PC that pass on the address their client called are served; `--hosts` allows names as well. Web pages are still refused. After an idea
  by Tony Dwire (#6).
- Qwen4 files with NVFP4 experts, as they are made for the Ember engine (experts in NVFP4, the word table for the layers in FP8, everything else in
  Q8_0), are loaded: `--model` takes the file. With 32 GB of RAM most of their experts live in graphics memory alone. Tried with one finetune on
  one Linux PC with an RX 7900 XTX, not on Windows: [numbers](docs/bench-results/2026-12-22-nvfp4-kv-on-main/README.md). `nv-test` checks their kernels.
- Qwen4: `--kv int8`, `--kv nvfp4` and `--kv q4_0` keep the context's keys and values in 8 or 4 bits instead of 16, so 1.7 or 2.6 times as many
  tokens fit on the card. This is not exact, and the first setting that gives up precision: only when asked for, and said at the start. With
  `int8` prompts are read as fast as before, in 4 bits 2 to 7% slower. `kv-test` and `attn-test --kv` check the kernels.
- Qwen4 GSQ-RCO files are loaded: `--model` takes the first part of the file. Their experts are i-quants of 2 to 3 bits (IQ1_M, IQ2_XXS, IQ2_XS,
  IQ2_S, IQ3_XXS, IQ3_S, another in every block), their large projections Q4_K, Q5_K, Q6_K or IQ4_XS, their words bf16. Nothing is rounded but the
  experts of the draft head inside the file, whose guesses are all checked. All experts fit into 24 GB of graphics memory. Tried with two such
  files on one Linux PC with an RX 7900 XTX, not on Windows: [numbers](docs/bench-results/2026-12-22-iquants-ngrams-on-drive/README.md).
  `iq-test` checks their kernels.
- Qwen4: `--ngrams ssd` leaves the word table for the layers (11 to 20 GiB) in its file instead of loading it into RAM, and reads the 16 rows
  every token needs from the drive when it is their turn. A table in 16 bits (38 GiB) is always read like this. The answers are the same to the
  last bit. With the table on an NVMe drive, writing was less than 1% slower than with it in RAM, reading a prompt of 40,000 tokens 1 to 2%
  slower and one of 4,096 tokens 6 to 8%: a prompt's first piece waits for its rows. While it has nothing to do, the engine reads one row
  a second, because a drive that has slept reads its next rows at less than half the speed. With 32 GB of RAM every expert of the files above and of
  those with NVFP4 experts then has its place in RAM. Tried on one Linux PC with one drive, not with the 8-bit and 4-bit files:
  [numbers](docs/bench-results/2026-12-22-iquants-ngrams-on-drive/README.md). `ngram-test` checks the kernels.

## 0.2.0 - 2026-12-21

**Faster**
- NemoChonk reads prompts 16 to 25% faster: 4,011 to 4,791 instead of 3,452 to 3,855 tokens per second. More of its work now runs on the graphics
  card's matrix units.
- Qwen4 reads prompts of 8K tokens and more 2 to 5% faster.
- 8-bit Qwen4 fills the graphics card with the right experts sooner: the first chats after a start are written about 5% faster (`--swaps` is 32 there).

**New**
- PCs with little RAM: when RAM is short, experts that are in graphics memory are no longer kept in RAM as well. 4-bit Qwen4 runs with 32 GB of RAM and
  a 20 GB card (tried by blocking the rest of the test PC's RAM). `--ram` sets how much RAM to use.
- Picture readers (`mmproj`) in F16 work, not only those in BF16. A quantized one is reported at the start instead of failing at the first picture.
- `pyroclast --version`, and the version in `/health`.

**Fixed**
- The server could stop with "arena too small" when nearly all experts that may give way to a growing chat belonged to the draft head.

**Unchanged**
- Writing speed is the same within the usual variation (+2%, 0% and -1%), and so is reading 2K-token prompts with Qwen4 (-1%).
- Guessing ahead still leaves the text as it would have been without it.

## 0.1.0 - 2026-12-21

The first numbered version: NemoChonk Nano 95B and Qwen4 35B-A3B (4-bit and 8-bit) on RDNA 3 and, untested, RDNA 4; Windows and Linux; AVX-512 and AVX2;
pictures, tools, JSON schemas, thinking and penalties.
