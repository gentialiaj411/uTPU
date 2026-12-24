# Serial messages for several tokens per pass

Status: defined, not built. The PC side can be written against this page. It extends the protocol in `rtl/board/board_ctrl.sv`, and
the existing `T`, `S`, `V` and `X` frames stay as they are. 115,200 baud, 8N1, numbers little-endian. The PC sends one frame and
waits for the reply before sending the next.

## Run a pass: `M`

| byte | field | meaning |
|---:|---|---|
| 0 | `4D` | |
| 1 | counts | low 4 bits: `count`, tokens in this frame. High 4 bits: `given`, how many of them are certain |
| 2 | `pos` | position of the first token |
| 3 | tokens | `count` 16-bit ids |
| 3 + 2 x count | CRC | |

The first `given` tokens are text that is already decided. The rest are guesses. Three uses:

- **Writing text:** `given` = 1. The first token is the last one the board returned, followed by the guesses.
- **Reading a prompt:** `given` = `count`. Nothing is checked, so the prompt also goes several tokens at a time.
- **End of a prompt:** some of each.

## Reply: `m`

| byte | field | meaning |
|---:|---|---|
| 0 | `6D` | |
| 1 | `accepted` | how many guesses were right, counted from the first until one is wrong |
| 2-3 | `next` | the model's own token after the last accepted one |
| 4-7 | cycles | clock cycles for the pass |
| 8-11 | logit | signed logit of `next`, to check against the C++ engine |
| 12 | CRC | |

If `out[i]` is the model's choice after token `i`, guess `token[i+1]` is right when it equals `out[i]`. Then
`next` = `out[given - 1 + accepted]`. The board has now kept `given + accepted` tokens, so the next frame starts at
`pos + given + accepted` with `next` as its first token. Rejected tokens need no cleanup, because later passes overwrite them.

## Ask what the board supports: `I`

Send the single byte `49`. The reply is 8 bytes: `69`, format version (`01`), largest `count`, context length (16 bits),
vocabulary size (16 bits), CRC. Ask once at the start and refuse to continue if the vocabulary is not the expected one. A board
without this feature ignores the byte, so a timeout means "use `T` frames".

`V` answers with version `03` on this build. The current Python client refuses versions it does not know, which is what we want.

## Errors

Same frame as today: `45`, code, next expected position. A rejected frame runs nothing.

| code | meaning |
|---:|---|
| 01 | a token is outside the vocabulary |
| 02 | `pos + count` is beyond the context |
| 03 | `pos` skips ahead of the next expected position |
| 04 | the pass took too long and was aborted |
| 06 | `count` is 0 or too large, or `given` is 0 or more than `count` |
| 07 | the CRC is wrong |

- After 06 or 07 the board discards bytes until the line has been quiet for 10 ms, and only then replies. Leftover bytes can
  therefore never be read as a command.
- An incomplete frame is dropped silently after 0.34 s, as today.
- **Retry:** sending the same frame again is always safe, because a position may be repeated. If no reply arrives within 6 s, or a
  reply has a bad CRC, wait 0.4 s, discard any received bytes and send the frame again. The board aborts by itself after 5.4 s.

## CRC

CRC-8, polynomial `07`, starting value `FF`, no reflection, no final XOR, over every earlier byte of the frame. The text
`123456789` gives `FB`. The CRC is new: without it, one wrong bit would change the text and nobody would notice.

## Examples

| what | bytes |
|---|---|
| Prompt of four tokens (1, 403, 260, 29) at position 0 | `4d 44 00 01 00 93 01 04 01 1d 00 99` |
| Reply: next 512, 17,000,000 cycles, logit 81,234 | `6d 00 00 02 40 66 03 01 52 3d 01 00 91` |
| Token 512 and guesses 300, 7000, 41 at position 4 | `4d 14 04 00 02 2c 01 58 1b 29 00 41` |
| Reply: 2 guesses right, next 8191, 18,193,642 cycles, logit -5 | `6d 02 ff 1f ea 9c 15 01 fb ff ff ff 86` |
| Token 8191 alone at position 7 | `4d 11 07 ff 1f e8` |
| Two given tokens and one guess (300, 301, 302) at position 10 | `4d 23 0a 2c 01 2d 01 2e 01 d0` |
| Info reply: up to 4 tokens, context 128, vocabulary 8192 | `69 01 04 80 00 00 20 e2` |

In the third example the next frame starts at position 4 + 1 + 2 = 7, which is the fifth example.
A four-token pass uses 25 bytes, about 2.2 ms. The pass itself takes about 350 ms.
