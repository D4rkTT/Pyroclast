# Qwen4 files with experts in i-quants, and the word table for the layers read from the drive, 2026-12-22

Two things that came together: Qwen4 35B-A3B files whose experts are i-quants of 2 to 3 bits (GSQ-RCO), and `--ngrams ssd`, which
leaves the word table for the layers (the n-gram table, `per_layer_token_embd.weight`) in its file and reads the 16 rows every token
needs from the drive. One of the two files tried has this table in 16 bits: 38.1 GiB, more than the PC's RAM. It cannot be loaded at
all, so it is always read from the drive.

Code: `main` 0.2.0 merged with the branch for NVFP4 experts and 8- or 4-bit keys and values (`e538999`), plus what this page is about.

One PC, Linux only: RX 7900 XTX 24 GB, Ryzen 9 7950X3D, 32 GB RAM (30.5 GiB usable), Ubuntu 26.04 (Linux 7.0), ROCm 10.1. The
models lie on a Crucial T500 1 TB (NVMe), formatted with NTFS. Nothing of this was run on Windows, on another card or with another
drive.

Models:

- `Dark-Frost-35B-RCO-Imatrix-IQ3_XXS-00001-of-00002.gguf`, a Qwen4 35B-A3B finetune, 14.5 GiB, with its draft head inside. Its second
  file is the word table for the layers in bf16, 38.1 GiB. Picture reader `mmproj-*-BF16.gguf` beside it.
- `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf`, 14.5 GiB, the same tensors of the same types. Its second file is the table in
  IQ4_NL, 10.7 GiB, so it can be loaded into RAM or left on the drive, and the two can be compared.
- `Dark-Frost-35B-NVFP4-Q8dense.gguf`, the file with NVFP4 experts of the [earlier page](../2026-12-22-nvfp4-kv-on-main/README.md),
  39.1 GiB, its table in FP8 (19.1 GiB): [below](#the-file-with-nvfp4-experts).

Settings: everything as it comes (`reserving 4.00` at the start), with the draft head. Every command and every server started fresh,
one at a time. The output of all of them: [raw](raw).

## The files

Experts in IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS or IQ3_S, another type in every block; the large projections in Q4_K, Q5_K, Q6_K or
IQ4_XS; the words in bf16. In memory every expert takes the same 3.625 bits per weight, whatever its type was, and nothing is rounded
but the experts of the draft head, which have 4 bits in the file. Its guesses are all checked, so that can cost speed and never text.

| | Table in RAM (GSQ-RCO) | Table on the drive (both files) |
| --- | --- | --- |
| In VRAM at the start | all 10,240 experts, other weights 1.95 GiB | the same |
| Longest chat as said at the start | 524,288 tokens | 524,288 tokens |
| RAM, page-locked | 11.7 GiB with the table, 10.8 to 11.0 GiB of experts | 0.9 GiB, 13.9 GiB of experts |
| Experts with a place in RAM | 8,000 to 8,192 of 10,496 (256 are the draft head's); the other 2,304 to 2,496 live in VRAM only | all |
| Ready after | 12.7 to 13.3 s | 9.1 to 9.5 s |

`pyroclast chat` with the Dark-Frost file at temperature 0 answered a question about the sky and 17 × 23 correctly, 262 tokens at 222
tokens per second: [raw](raw/chat-dark.txt).

## The table on the drive

A token needs 16 rows of the table's 160 million, picked by a hash of the last two or three tokens, so they lie all over the file.
While an answer is written, the GPU says at the start of a pass which rows it wants, a thread of the processor reads them while the
first block runs, and the GPU waits for their values where it would have looked them up. For a prompt the processor picks the rows
itself and reads those of the next chunk while the GPU works on this one. Only the first chunk of a prompt has to wait for its rows.

### The answers are the same

- Logits of the last 100 of 6,000 tokens of `src/engine.rs` ([ids](raw/ids6000.txt)), GSQ-RCO file: the same 99,328,000 bytes with
  `--ngrams ram` and `--ngrams ssd`, token by token and read as a prompt, with `--chunk 2048` and `16384`:
  [raw](raw/logits-ram-and-drive.txt).
- `check` prints the same numbers with both ([RAM](raw/check-gsq-ram.txt), [drive](raw/check-gsq-ssd.txt)), and `same --at 5000`
  writes texts with the same fingerprints (`efd76f9a`, `9b003590`, `eba7d2ae`: [RAM](raw/same-gsq-ram.txt),
  [drive](raw/same-gsq-ssd.txt)).
- `ngram-test`, in all four builds of the kernels (8-bit, 4-bit, NVFP4, i-quants): the values the processor makes of the bytes of 2,048
  rows are those the kernels make of a table in RAM, 0 of 262,144 differ as f32 and as f16; of 87,296 rows asked for by `d_ple_ask`
  none is another than the processor picks; `d_ple_got` waits for an answer that comes 30 ms late: [raw](raw/kernel-tests.txt).
- The rows read from both tables are those gguf-py reads, 0 of 3,145,728 values differ in each: [raw](raw/readers.txt).

### Speed

`pyroclast bench` (a prompt of 4,096 tokens, then 256 written, three rounds) and `pyroclast bench --pp 40000 --rounds 2`. The text is
this program's source. Tokens per second, all rounds:

| File, table | Reading 4,096 tokens | Writing after them | Reading 40,000 tokens | Writing after them |
| --- | --- | --- | --- | --- |
| GSQ-RCO, in RAM | 6,157, 6,122, 6,112 | 317.5, 307.7, 261.1 | 5,688, 6,116 | 261.6, 271.5 |
| GSQ-RCO, on the drive | 5,707, 5,681, 5,786 | 315.7, 306.9, 259.3 | 5,988, 6,040 | 260.8, 270.1 |
| Dark-Frost, on the drive | 5,603, 4,254, 5,695 | 326.4, 300.7, 272.7 | 5,926, 5,978 | 261.8, 264.9 |

[GSQ-RCO in RAM](raw/bench-gsq-ram.txt), [on the drive](raw/bench-gsq-ssd.txt), [Dark-Frost](raw/bench-dark.txt).

- **Writing** is less than 1% slower with the table on the drive. The 16 rows of a token take 0.2 ms and are read while the first
  block runs; a pass takes 7 ms. Without guesses both ways write 136 tokens per second (`same`).
- **A prompt of 4,096 tokens** takes 0.71 to 0.72 s instead of 0.67, 6 to 8% longer. It is one chunk, and a chunk that nothing came
  before waits for its rows: this text needs 42,101 different ones.
- **A prompt of 40,000 tokens** takes 6.62 to 6.68 s instead of 6.54, 1 to 2% longer: only its first chunk waits.
- Two rounds stand out, one of them with the table in RAM: 7.03 s for 40,000 tokens instead of 6.54, and 0.96 s for 4,096 tokens
  instead of 0.72. Five more starts with five rounds each read 4,096 tokens in 0.71 to 0.73 s every time:
  [raw](raw/bench-repeat.txt).

The standard benchmark (`tools/bench.py`, through the server, medians of three):

| File, table | Reading 5,552 tokens | Writing after them | Reading 22,197 tokens | Writing after them | Sanity checks | Run |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| GSQ-RCO, in RAM | 6,224.4 | 223.6 | 6,015.3 | 220.6 | 9 of 12 | [run](standard-gsq-ram/2026-12-22-pyroclast-xtx-152413/README.md) |
| GSQ-RCO, on the drive | 6,210.0 | 222.3 | 6,047.7 | 220.6 | 9 of 12 | [run](standard-gsq-ssd/2026-12-22-pyroclast-xtx-152521/README.md) |
| Dark-Frost, on the drive | 6,186.1 | 227.9 | 6,038.0 | 219.1 | 9 of 12 | [run](standard-dark-frost/2026-12-22-pyroclast-xtx-152302/README.md) |

No difference here, because these prompts are lists of records that repeat the same words: of the 88,512 rows of the shorter one
4,960 are different ones, of the 354,832 of the longer one 10,656 ([raw](raw/rows-needed.txt)). A row is read once per chunk.

The missed sanity checks: the GSQ-RCO file wraps two right answers in a code fence, which the checks do not accept, and once says
that it will call a tool without calling it, with the table in RAM and on the drive alike. The Dark-Frost file wraps two right
answers in a code fence and gives one right answer in a sentence where only the value was asked for.

### What the drive does

How the rows are read was measured on this drive, not guessed. Rows per second, each row one read of a 4 KiB page past the file cache:

| | |
| --- | --- |
| 64 threads, each with one read on its way | 480,000 |
| 128 threads | 630,000 |
| Through the reader of the engine, 128 threads, values made of the bytes | 628,000 (bf16 table), 658,000 (IQ4_NL) |
| A row across two pages (one in 16 of a bf16 table) read as one read of two pages | 310,000 with 64 threads, 330,000 with 128 |
| The rows of a chunk asked for in sorted order | 310,000 with 64 threads, 350,000 with 128 |
| The first 65,536 rows after 3 s or more without a read | 250,000 |
| The same with one read every second or every two | 610,000 to 620,000 |

[order](raw/drive-order.txt), [two pages](raw/drive-two-pages.txt), [rest](raw/drive-rest.txt), the reader: [raw](raw/readers.txt);
the sources of the three probes lie beside their output (`raw/drive-*.rs`).

So a row across two pages is read as two reads of one page, the rows of a chunk are sorted (each is read once) and then taken in
long strides through the list, and the engine reads one row a second when it has nothing to do. That last one means that this drive
does not go into its deepest sleep while a server with `--ngrams ssd` runs. 65,536 rows are what a prompt of 4,096 tokens can ask
for: after a pause they would take 0.26 s instead of 0.11.

The 16 rows of a token every 10 ms took 0.85 ms on average and 2.9 ms at worst with the bf16 table. With one more row every 0.5 ms in
between they took 0.21 ms and 0.38 ms at worst, so that is what the engine does while an answer is written.

## The file with NVFP4 experts

Its table takes 19.6 GiB of page-locked RAM, which leaves room for fewer than 2,000 experts on this PC. With `--ngrams ssd` all of
them have their place:

| | `--ngrams ram` | `--ngrams ssd` |
| --- | --- | --- |
| RAM, page-locked | 19.6 GiB, and 3.5 GiB of experts | 0.5 GiB, and 17.3 GiB of experts |
| Experts that live in VRAM only | 8,512 | none |
| Longest chat as said at the start | 69,632 tokens, with chunks of 4,096 | 524,288 tokens, with chunks of 16,384 |
| Ready after | 18.2 to 18.4 s | 13.8 to 13.9 s |
| Reading 4,096 tokens | 0.672, 0.656, 0.655 s (6,098, 6,247, 6,250 tok/s) | 0.722, 0.705, 0.690 s (5,673, 5,808, 5,937 tok/s) |
| Writing 256 tokens after them | 328.4, 337.0, 280.2 tok/s | 308.6, 331.5, 284.9 tok/s |

[RAM](raw/bench-nvfp4-ram.txt), [drive](raw/bench-nvfp4-ssd.txt). The numbers of the left column follow the RAM that happens to be
free and differ from start to start: see the [earlier page](../2026-12-22-nvfp4-kv-on-main/README.md#memory). A prompt of 4,096
tokens takes 5 to 8% longer with the table on the drive, as with the other files.

363 experts of this file do not fit into VRAM beside the rest. Those are computed by the processor when a token needs them, and its
sums differ in the last bits from the GPU's, so two starts with the table in RAM already give different logits (mean KL 0.001 to
0.002, the same most likely token for 99 or 100 of 100 positions), and the texts of the rounds above are not the same texts. Two
starts with the table on the drive gave the same logits to the last bit, and RAM against drive differs as much as RAM against RAM:
[raw](raw/logits-ram-and-drive.txt). That the values of an FP8 table are the same from the drive is what `ngram-test` shows.

## Checks

- `cargo test --release`: 63 pass, 5 are skipped (they need files or measure speed): [raw](raw/unit-tests.txt).
- `iq-test`: the kernels for all nine pairs of expert types, for the projections in Q4_K, Q5_K, Q6_K and IQ4_XS and for the words in
  bf16 against `src/qwen4/iq.rs`; `ngram-test` as above: [raw](raw/kernel-tests.txt).
- The weights read from the Dark-Frost file are those gguf-py reads: 20 tensors of all ten types, 1,048,576 weights each, none
  differs (`iq::tests::real_files` with `tools/gguf_weights.py`): [raw](raw/readers.txt).
- `check` with both files: 2, 3 and 4 tokens per pass are identical to the last bit, the chosen blocks match a plain sort and
  `verify_sampler` agrees. Decode against prompt at its seven positions: mean KL at most 0.0003 with the Dark-Frost file (the same
  most likely token 12 of 12 times, 11 of 12 at one position) and at most 0.005 with the GSQ-RCO file (11 of 12 at one position):
  [Dark-Frost](raw/check-dark.txt), [GSQ-RCO](raw/check-gsq-ram.txt).
- `same --at 5000`: 200 of 200 tokens identical with and without guessing at all three temperatures, with both files, 190 to 290
  tokens per second with guesses against 136 without: [Dark-Frost](raw/same-dark.txt).
- `tools/server_test.py` with the Dark-Frost file, through a link whose name begins with `Qwen4`: 40 of 40, with pictures, tools,
  restored chats and four requests at once: [raw](raw/server-test-dark.txt).
- The code of the other files: for all ten chips, of the 6,850 kernels that were there before (NemoChonk 169, `probe` 6, Qwen4 in
  8 bits, in 4 bits and for NVFP4 files 170 each) 6,790 disassemble to the same instructions. The other 60 are `d_ple_rows` and
  `p_ple_rows` in the three kinds of Qwen4 objects: two lines each, the distance to their table of constants. None is gone. 330 are
  new (11 in each Qwen4 object), and the objects for files with i-quants: [raw](raw/kernels-before-and-after.txt).
- `d_ple_ask` and `d_ple_got` spill no registers (looked at for gfx1100, gfx1150 and gfx1201).
- `--features as-rdna4`: `iq-test` and `ngram-test` pass, and the logits of 60 positions after 5,940 tokens are identical to the
  normal build's to the last bit, decode and prompt, for the GSQ-RCO file with the table in RAM and on the drive and for the
  Dark-Frost file, with `PYROCLAST_PROMPT_GDN=fp32 PYROCLAST_PROMPT_ATTN=fp32`: [raw](raw/as-rdna4.txt).
- The Windows build was only type-checked (`cargo check --target x86_64-pc-windows-msvc`, with Rust 1.99.1, because the PC has the
  Windows target for that version only), never run. There every thread that reads rows has a file handle of its own, opened with
  `FILE_FLAG_NO_BUFFERING`.
- Not tried: `--ngrams ssd` with the 8-bit and 4-bit Qwen4 files, a table on a slower drive, `PYROCLAST_SUMS=1` with these files.

## After the merge with main

`main` had gained a third model (Muse Glimmer) with kernels of its own in the meantime. The checks were repeated on the merged code,
on the same PC with the same settings:

- `cargo test --release`: 74 pass, 5 are skipped: [raw](raw/merged/unit-tests.txt).
- `iq-test`, `ngram-test` and `kv-test` pass: [raw](raw/merged/kernel-tests.txt).
- The GSQ-RCO file: the logits of the last 100 of the same 6,000 tokens (`raw/ids6000.txt`, `--chunk 2048`) are the same bytes with
  the table in RAM and on the drive, and the same as before the merge, decode and prompt: [raw](raw/merged/logits-md5.txt).
- `check` with the Dark-Frost file and with the file with NVFP4 experts: 2, 3 and 4 tokens per pass are identical to the last bit.
  Its text is made of source files, which the merge changed, so its seven positions hold other words than above: decode against
  prompt has a mean KL of at most 0.022 with the Dark-Frost file and at most 0.010 with NVFP4 experts, both at position 3000 (with
  each file the same most likely token 12 of 12 times, 11 of 12 at one position): [Dark-Frost](raw/merged/check-dark.txt),
  [NVFP4](raw/merged/check-nvfp4.txt). With the text from before the merge (`--text`, the five files of `SAMPLE` in `src/main.rs`
  as they were in commit 414379b, one after another) the merged code gives the numbers from before the merge at all seven positions:
  [raw](raw/merged/check-dark-old-text.txt).
- `same --at 5000`: 200 of 200 tokens identical with and without guessing at all three temperatures, with the Dark-Frost file and
  with the GSQ-RCO file and its table on the drive: [Dark-Frost](raw/merged/same-dark.txt), [GSQ-RCO](raw/merged/same-gsq-ssd.txt).
- The file with NVFP4 experts, `bench --ngrams ssd`: 4,096 tokens read in 0.69 to 0.71 s: [raw](raw/merged/bench-nvfp4-ssd.txt).
- `tools/server_test.py` with the Dark-Frost file: 40 of 40: [raw](raw/merged/server-test-dark.txt).
- The code of the other files, against `main` (99836cd) for all ten chips: of the 7,420 kernels that were there (now with Muse
  Glimmer's) 7,360 disassemble to the same instructions. The other 60 are `d_ple_rows` and `p_ple_rows` as above, two lines each.
  None is gone: [raw](raw/merged/kernels-main-and-merged.txt).

## Both ways to leave the table on the drive

After this work, `main` got a way of its own to leave the table on the SSD (`--table disk`, `src/rows.rs`), tables in bf16 and Q8_0 for every kind
of file, and `--ple`. The branch was merged with it (`main` at 2c2e6f5), so one program has both: with `--table disk` the processor looks the
rows up, waits for them and hands them to the GPU; with `--ngrams ssd` the GPU asks for them, as described above. The same PC, the same drive,
default settings, the two ways in turns and each of them twice (the table in RAM once):

| | Table in RAM | `--table disk` | `--ngrams ssd` |
| --- | ---: | ---: | ---: |
| GSQ-RCO file, first prompt of 4,096 tokens | 0.67 s | 0.94 s | 0.72 s |
| GSQ-RCO file, the next two | 0.67 s | 0.74 to 0.76 s | 0.72 s |
| GSQ-RCO file, first prompt of 40,000 tokens | 6.52 s | 7.35 to 7.41 s | 6.68 to 6.70 s |
| GSQ-RCO file, the second | 6.54 s | 6.78 to 6.83 s | 6.63 to 6.65 s |
| Dark-Frost file, first prompt of 4,096 tokens | | 1.06 s | 0.72 s |
| Dark-Frost file, the next two | | 0.76 to 0.78 s | 0.72 s |
| Dark-Frost file, first prompt of 40,000 tokens | | 7.44 to 7.45 s | 6.69 s |
| Dark-Frost file, the second | | 7.00 to 7.01 s | 6.63 to 6.64 s |
| Writing without guesses, both files | 136 to 137 tok/s | 131 to 133 tok/s | 134 to 136 tok/s, once 132 |

Raw: `bench` and `same --at 5000 --text` (the text of `same` from before the merge) for
[GSQ-RCO in RAM](raw/both-readers/bench-gsq-table-ram.txt), [with `--table disk`](raw/both-readers/bench-gsq-table-disk.txt),
[with `--ngrams ssd`](raw/both-readers/bench-gsq-ngrams-ssd.txt), [Dark-Frost with `--table disk`](raw/both-readers/bench-dark-table-disk.txt),
[with `--ngrams ssd`](raw/both-readers/bench-dark-ngrams-ssd.txt), and the `same-*.txt` beside them. Writing with guesses depends on how many of
them are right: 187 to 291 tokens per second either way.

- The logits of the last 100 of the same 6,000 tokens are the same bytes with the table in RAM, with `--table disk` and with `--ngrams ssd`,
  and the same as before the merge: [raw](raw/both-readers/logits-md5.txt). `same` wrote the texts it wrote before the merge.
- `cargo test --release`: 82 pass, 5 are skipped. `iq-test`, `ngram-test`, `kv-test`, `table-test` (GSQ-RCO file) and `share-test` (GSQ-RCO
  file, `--card 12`: the kernels that read experts from RAM, now also for i-quants) pass: [raw](raw/both-readers/kernel-tests.txt),
  [unit tests](raw/both-readers/unit-tests.txt).
- `check` with the Dark-Frost file and `--ngrams ssd`: 2, 3 and 4 tokens per pass identical to the last bit, mean KL at most 0.003, the same most
  likely token 12 of 12 times at all seven positions: [raw](raw/both-readers/check-dark-ssd.txt). `tools/server_test.py` with it: 40 of 40:
  [raw](raw/both-readers/server-test-dark.txt).
- Not done again after this merge: the comparison of all kernels' disassembly, `--features as-rdna4`, the readers against gguf-py, the Windows
  type check. The code for RDNA 2 cards that `main` now has was compiled with the kernels for i-quants and never run.

## After the merge with version 0.2.2

Version 0.2.2 changed how a folder given to `--model` is searched and no kernel. After merging it, these were run again on the same PC
(`raw/after-0.2.2`): `cargo test --release` (83 pass, 5 left out), `iq-test`, `ngram-test` and `table-test` (pass), `logits` of the GSQ-RCO file
with `--table ram`, `--table disk` and `--ngrams ssd` (the same bytes three times, and the same as before), `check` with the Dark-Frost file and
`--ngrams ssd` (passes with the same numbers), `same --at 5000` with both files and `--ngrams ssd` (200 of 200 identical, the same texts as
before, 134 to 136 tokens per second without guesses), `bench` with the Dark-Frost file (4,096 tokens in 0.72 to 0.73 s) and the server test
(all 40 checks). Nothing else was run again.
