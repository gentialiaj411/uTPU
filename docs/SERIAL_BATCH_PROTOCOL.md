# Serial messages for several tokens per pass

Status: the PC side is built (`engine/src/board_client.cpp`) and tested against a simulated board. The board's controller (`rtl/board2/`)
and the decoder that runs such passes ([DECODE2.md](DECODE2.md)) each work in simulation. Nothing has run on a board.
This extends the protocol in `rtl/board/board_ctrl.sv`. The existing `T`, `S`, `V` and `X` frames keep their format. 115,200 baud,
8N1, numbers little-endian, CRCs high byte first. The PC sends one frame and waits for the reply before sending the next.

The first version of this page had five mistakes that could change the text without anyone noticing. They are listed
[at the end](#what-changed-from-the-first-version).

## Run a pass: `M`

| byte | field | meaning |
|---:|---|---|
| 0 | `4D` | |
| 1 | counts | low 4 bits: `count`, tokens in this frame. High 4 bits: `given`, how many of them are certain |
| 2 | `pos` | position of the first token |
| 3 | `tag` | any number. The reply repeats it. The PC uses the next number for every new frame |
| 4 | text | number of the text. The PC uses the next number whenever it sends position 0 in a new frame |
| 5 | tokens | `count` 16-bit ids |
| 5 + 2 x count | CRC | 2 bytes |

The first `given` tokens are text that is already decided. The rest are guesses. Three uses:

- **Writing text:** `given` = 1. The first token is the last one the board returned, followed by the guesses.
- **Reading a prompt:** `given` = `count`. Nothing is checked, so the prompt also goes several tokens at a time. `next` only
  matters after the last prompt token.
- **End of a prompt:** some of each.

## Reply: `m`

| byte | field | meaning |
|---:|---|---|
| 0 | `6D` | |
| 1 | `tag` | copied from the frame this answers |
| 2 | `accepted` | how many guesses were right, counted from the first until one is wrong |
| 3-4 | `next` | the model's own token after the last accepted one |
| 5-8 | cycles | clock cycles for the pass |
| 9-12 | logit | signed logit of `next`, to check against the C++ engine |
| 13-14 | CRC | |

If `out[i]` is the model's choice after token `i`, guess `token[i+1]` is right when it equals `out[i]`. Then
`next` = `out[given - 1 + accepted]`. The board has now kept `given + accepted` tokens, so the next frame starts at
`pos + given + accepted` with `next` as its first token. Rejected tokens need no cleanup, because later passes overwrite them.

## Which positions the board accepts

The board tracks the next expected position and accepts any `pos` up to it. For `M` frames:

- **Starting a pass sets it to `pos`. Finishing the pass sets it to `pos + given + accepted`**, even if it was higher before. A
  repeated frame can overwrite later positions with rejected guesses, so those positions no longer count.
- A text can start at position 0 at any time. `X` is not needed first. The board keeps the text number of that frame.
- **A frame past position 0 must carry that number, or it is refused with error 09.** Otherwise a late frame of an earlier text could
  fit into this one by chance.
- **After `X`, a `T` frame or a reset the board holds no `M` text,** so only an `M` frame at position 0 is accepted.
- **From the first accepted `M` frame until `X`, `T` and `S` frames are refused with error 08.** They have no CRC, so stray bytes
  could otherwise run as one. The Python client sends `X` before its `T` frames already.

## Ask what the board supports: `I`

Send the single byte `49`. The reply is 9 bytes: `69`, format version (`02`), largest `count`, context length (16 bits),
vocabulary size (16 bits), CRC (2 bytes). Ask once at the start and refuse to continue if the vocabulary is not the expected one.

`V` answers with version `03` on this build. The current Python client refuses versions it does not know, which is what we want.

A board without this feature ignores `I`. A lost byte looks the same, so silence alone proves nothing. The PC waits 0.5 s, then asks
`V`. Two answers of `01` or `02` in a row, each after a silent `I`, mean an older build that only knows `T` frames. Keep asking for
8 s, because the board may still be finishing a pass for a program that was closed. `T` frames have no CRC and cannot tell which
vocabulary the board has, so the PC must not fall back to them unless the user asked for it.

## Errors

Same frame as today: `45`, code, next expected position. A refused frame runs nothing.

| code | meaning |
|---:|---|
| 01 | a token is outside the vocabulary |
| 02 | `pos + count` is beyond the context |
| 03 | `pos` skips ahead of the next expected position |
| 04 | the pass took too long and was aborted |
| 06 | `count` is 0 or too large, or `given` is 0 or more than `count` |
| 07 | the CRC is wrong |
| 08 | a `T` or `S` frame while `M` frames write a text |
| 09 | the frame does not continue the text the board holds: another text number, or no `M` text since `X` or a `T` frame |
| 0A | a KV scale did not fit the decoder's memory, so the result would be wrong. The text ends where the pass began |

The board checks 06 as soon as the counts byte arrives, because the length depends on it. Then the CRC, then 01, 02, 03 and 09.
Error 0A comes at the end of a pass, instead of a reply. It returns for every pass until a text starts at position 0.

**On the board:**

- After 06, 07 or 08 it discards bytes until the line has been quiet for 10 ms, and only then replies.
- After a first byte that is not a command it does the same but sends no reply. The byte may belong to a frame whose start was lost.
- An incomplete frame is dropped silently after 0.34 s, as today.
- Bytes that arrive during a pass or a reply are ignored, as today. It aborts a pass by itself after 5.4 s.

**On the PC:**

- **Retry:** sending the same frame again, tag included, is always safe. Do it after no reply within 6 s, a damaged reply, or any
  error except 03 and 09. First wait 0.4 s and discard any received bytes. Stop with an error after six attempts.
- A reply that has started must be complete within 0.25 s. Otherwise it was cut off.
- A valid reply with another tag answers an earlier frame. Skip it and keep waiting.
- **After 03 or 09** the board has lost the text, for example because it was reset. Send the whole accepted text again from position 0, with a new text number. Do
  not continue from the position in the error frame: error frames have no CRC. They need none, because the PC never takes text from them.
- Check that a reply makes sense: `accepted` is at most the number of guesses, `next` is in the vocabulary, and `next` differs from the
  first rejected guess.

## CRC

CRC-16, polynomial `1021`, starting value `FFFF`, no reflection, no final XOR, over every earlier byte of the frame. The text
`123456789` gives `29B1`. The high byte goes first, so the hardware can run the CRC over the whole frame and expect zero.

It finds every frame with up to three wrong bits (`engine/tests/host_test.cpp` tries them all) and every damaged stretch of up to 16
bits. Heavier damage gets past it about once in 65,000 times. The old `T` frames have no CRC.

## Examples

`engine/tests/host_test.cpp` reads this table and checks both ends against it.

| what | bytes |
|---|---|
| Info request | `49` |
| Info reply: up to 4 tokens, context 128, vocabulary 8192 | `69 02 04 80 00 00 20 92 04` |
| Prompt: four tokens (1, 403, 260, 29) at position 0, tag 0, text 1 | `4d 44 00 00 01 01 00 93 01 04 01 1d 00 67 d7` |
| Prompt reply: next 512, 17,000,000 cycles, logit 81,234 | `6d 00 00 00 02 40 66 03 01 52 3d 01 00 7e 8f` |
| Guesses: token 512 and guesses 300, 7000, 41 at position 4, tag 1 | `4d 14 04 01 01 00 02 2c 01 58 1b 29 00 dd a0` |
| Damaged frame: the same with one wrong bit | `4d 14 04 01 01 00 02 28 01 58 1b 29 00 dd a0` |
| Damaged frame reply: error 07, next expected position 4 | `45 07 04` |
| Guesses reply: 2 guesses right, next 8191, 18,193,642 cycles, logit -5 | `6d 01 02 ff 1f ea 9c 15 01 fb ff ff ff 9e 0e` |
| Other text: the next frame, but with text number 9 | `4d 11 07 02 09 ff 1f 6d 00` |
| Other text reply: error 09, next expected position 7 | `45 09 07` |
| One token: 8191 alone at position 7, tag 2 | `4d 11 07 02 01 ff 1f c4 a1` |
| Mixed: two given tokens and one guess (300, 301, 302) at position 10, tag 3 | `4d 23 0a 03 01 2c 01 2d 01 2e 01 34 9e` |

After "Guesses reply" the next frame starts at position 4 + 1 + 2 = 7, which is the "One token" example.
A four-token pass uses 30 bytes, about 2.6 ms. The pass itself takes about 350 ms.

## What changed from the first version

Each of these could give a wrong text with no error:

| mistake | what could happen | fix |
|---|---|---|
| Replies did not say which frame they answer | A repeated or late reply was taken as the answer to the next frame | `tag` |
| The next expected position was only described for normal use. Today's hardware never lowers it | A repeated old frame overwrote accepted tokens with rejected guesses, and the board carried on | It is set by every pass |
| Leftover bytes were only discarded after errors 06 and 07, and `T` was always allowed | A frame that lost its first bytes could run as a `T` frame and overwrite an earlier token | Discard after any unknown byte, and error 08 |
| CRC-8 | One in 230 frames with two to four damaged bytes was accepted | CRC-16 |
| "A timeout means use `T` frames" | One lost byte at the start would have switched off all error checking | Ask `V` as well, and never fall back silently |

Joining the two halves showed two more gaps. Format 2 closes them:

| gap in format 1 | what could happen | fix |
|---|---|---|
| Frames did not say which text they belong to | A copy of an old frame, delivered late, ended exactly where a new text had got to. It replaced tokens unnoticed | Text number, error 09 |
| `X` allowed `T` frames again, and an `M` text could go on after them | Stray bytes that look like `X` and then like a `T` frame replaced the first token | After `X` or `T` only position 0 is accepted |

**What is left:**

- **The text number has 8 bits, so it repeats after 256 texts.** A late frame can still fit if it is exactly 256 texts old (or a multiple), has
  a correct CRC, and ends exactly where the new text has got to. 256 texts take many minutes, and a USB cable does not hold a frame that long.
- **A program that starts again picks its first number from the clock.** A frame left over from the run before has the same number about once
  in 256 times. It then also has to fit the position.
- **Replies carry the tag but no text number.** A reply is taken for another frame's only if it is exactly 256 frames late.
- **Damage that the CRC misses,** about once in 65,000 heavily damaged frames, as before.
- **Wrong weights.** No frame can show that the board computed with a wrong flash image. `utpu-chat` compares 15 known answers before the first text
  ([what that finds](JOINED.md)).
