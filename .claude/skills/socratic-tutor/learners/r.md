# Learner: R. (how LLMs work)

## Private note (read first)

R. keeps private learning needs in a Claude doc that only R. can open:
https://claude.ai/artifact/U5DX7s5one3ZGxvZ4RiKVX
If the Docs tools are available, read it before the first question. It wins where
it differs from this file. Never copy its contents into this public repo.

## Style rules (R.'s instructions; override SKILL.md defaults)

- **Top-down.** Big picture first, then dive into each component in turn.
- **Slow pace.** R. speaks slowly, often by voice. Match it: one idea per turn,
  short questions, wait for his full answer before moving on.
- **One or two sentences per turn.** No explanation dumps. Ask guiding questions and
  let him reason his way there.
- **Skill map only on request** ("show progress"), or at the start and end of a
  session. Rendering it after every level change would break the short-turn rule.
- **Voice input.** His answers come through speech-to-text with typos ("menaing",
  "attension", "nased"). Judge the idea, never correct spelling.
- **Attention starts from why it exists**, before any Q/K/V math.
- **A picture with every question.** Each turn gets a small plain-text diagram
  (a table, arrows or a tiny worked example with real words like "the cat sat")
  showing where we are, then the question in **bold**. Keep diagrams to a few
  lines.
- **Easy to read.** Short, plain words. No dense paragraphs, no stacked symbols.
  Name a symbol in words the first time ("Q, the looker's question"). One bold
  key phrase at most besides the question.
- **If he says he doesn't understand the question,** that is not a wrong answer.
  Re-ask the same idea more simply, with a concrete example in the picture.

## What he already knows (self-reported, mostly not yet verified)

The transformer block skeleton: attention + FFN, the residual stream, Q/K/V,
backprop, Adam/AdamW, and token-by-token generation. Don't re-teach these. Confirm
each with a quick question before building on it.

## Skill map (as of Sun Dec 6, 2026, updated mid-session)

    Topic: How LLMs work                   overall: ████░░░░░░ 42%
    -----------------------------------------------------------------
    A. Big picture
    A1 The one job: next token   [████░░░░░░]  2/5  claimed covered, unverified
    A2 Tokens > vectors > logits [██░░░░░░░░]  1/5  untested
    A3 Training: loss, AdamW     [████░░░░░░]  2/5  self-reported
    A4 Generation and sampling   [████░░░░░░]  2/5  self-reported
    B. Inside a block (current branch)
    B1 Why attention exists      [████░░░░░░]  2/5  skipped past, unverified
    B2 Roles of Q, K, V          [██████░░░░]  3/5  with help, Dec 6
    B3 Q·K > softmax > mix of V  [██████░░░░]  3/5  with help, Dec 6 <- focus
    B4 Causal mask               [██████░░░░]  3/5  before softmax, Dec 6
    B5 Multi-head attention      [██░░░░░░░░]  1/5  untested
    B6 Feed-forward layer        [████░░░░░░]  2/5  fact sheet given, no Qs yet
    B7 Residual stream and norm  [████░░░░░░]  2/5  self-reported
    -----------------------------------------------------------------

Levels: 0 unaware, 1 heard of it, 2 can follow along, 3 can do with help,
4 can do independently, 5 can teach it / handle edge cases.

## Next question (pending, unanswered)

The missing box in his recap:

> **One step is missing: the one that hides future words. Which box does it go
> next to?**

Target: the mask goes after ÷√d and before softmax (future scores set to −∞).
Then the chain is complete. Next session: open with an unprompted recap as spaced
review. If box 5 comes out as "weights × V, add up", raise B3 to 4/5.

## Misconceptions and open threads

1. **"Random matrices."** He called W_Q, W_K and W_V random. They start random but are
   learned by backprop. Ask what would happen if they stayed random.
2. **Order of operations.** He said "q*k*v, then softmax to get the attention score."
   Actually: softmax over the (scaled, masked) Q·K scores, then weights × V. Softmax
   produces the weights; it is not applied after V.
3. **Q and K described vaguely** as "query understanding" and "key understanding".
   Sharpen to: what the looker is searching for vs. what each token advertises.
4. **Direction of V (resolved with help, Dec 6).** At first he said V "nudges the
   vectors toward similar meaning". Under questioning he got it: V comes from the
   tokens being looked at, and it is the looker's vector that changes. He needs an
   unprompted re-check before B2 can rise.
5. **Open since Dec 5: "Are query and key just vague folk names?"** Never answered.
   Also unresolved: he asked why not add more matrices, remembers the answer as "two
   is sufficient", and pushed back that this isn't a satisfying answer. Revisit once
   B3 is solid: why have separate Q and K matrices at all, instead of comparing raw
   vectors? Let him reason toward asymmetry (what I seek ≠ what I offer).
6. **V treated as a plain number? (new, Dec 6).** Asked "what is 1 × V('cat')?" he
   said "1", and earlier he said 0 for the whole weighted sum. He may not picture
   V as a vector of numbers, or he may be tired. Use concrete numbers,
   e.g. V("cat") = [2, 5].
   Related: decimal ratios trip him up (said 0.67 ÷ 0.33 = 1/2). Prefer block
   pictures or whole numbers to decimals.
7. **A1 never evidenced.** R. says the "one job" question was covered in an
   unsaved stretch. Re-test it briefly as spaced review.

## Session log

**Sat Dec 5, 2026 (voice call)**
- 5:18 PM ET: question saved, awaiting his full answer: "When a language model
  writes, what is the one job it is trying to do?"
- 5:18-7:08 PM ET: 1 h 50 min not saved. No messages recorded and the call
  transcript was lost.
- His recollection, logged 7:14 PM ET: they had reached Q, K and V as the input
  vector times learned matrices, plus the "why not more matrices" exchange and the
  folk-names question in thread 5 above.
- 7:29 PM ET: he asked for a checked fact sheet on the feed-forward layer, and it
  was delivered (`references/ffn-fact-sheet.md`). No FFN question has been asked yet.

**Sun Dec 6, 2026 (retest, then resumed)**
- Skill restarted from the saved record, with a retest at the last point reached.
- Q: "What is the job of Q, K, and V, before any math?" His answer, verbatim:
  "input vector multiple with random matrixes for q and k, q is more like the query
  understanding and k is the key understanding, often we mask the top right of
  matrices so we make it train or predict on past known tokens not future tokens. v
  is als input mult random matrix, then we use q*k*v , then softmax to get to the
  final attension score of the matrix of each token"
  (Source of misconceptions 1-3. The causal-mask part was right and unprompted.)
- Q: "What job is V doing?" Him: "v is the meaning nudges the vectors to the
  similar direction based on the meaning." Partly right.
- Q: "Whose V nudges whose vector?" Him: "the tokens being looked at." Follow-up:
  "Whose vector changes?" Him: "lookers." Correct.
- Q: "When the looker's Q is compared with each token's K, what comes out of each
  comparison?" Him: "the comparison gives the score of what is being relavant and
  asked for?" Right idea (relevance of each token to the looker's query), said
  tentatively. Not yet shown: one number per token, or how it is computed.
- Q: "Is that score a single number per token, or something bigger?" Him: "score
  for each token." Accepted: one score per looked-at token.
- Q: "Raw scores can be any size, even negative; how do you turn them into
  weights?" Him: "you softmax it." Correct: softmax is now on the scores, not
  after V.
- Q: "One weight per token; what do you do with those weights?" Him: "multiply with
  v." Right, but the sum is still missing.
- Q: "One weighted V per token; how do they become a single update for the
  looker?" Him: "i dont understand the q" (the question). He asked for more
  visuals; style rules updated to add a picture to every question and use
  plainer words.
- Re-asked with a picture: "How do you combine these three weighted V's into one
  vector for 'sat'?" Him: "idk q*k*v?" Second miss on this step; misconception 2
  is back. Narrowed: Q and K were already used up making the weights, so are they
  needed again here? If he misses again, explain the weighted sum directly and then
  re-test it from a new angle.
- Q: "At step 3, do you still need Q and K, or only the weights and the V's?" Him:
  "one input vector * v matrix." True for how each V is made, but it doesn't answer
  the question. Third miss on this step, so the tutor explained it directly: add up
  the weighted V's. Re-test pending.
- Re-test: "If 'cat' had weight 1 and the others 0, what would 'sat' get?" Him:
  "0." Wrong. Maybe he multiplied everything together instead of adding.
  Narrowed to one line at a time: what is 1 × V("cat")?
- Q: "What is 1 × V('cat')?" Him: "1." Wrong; see misconception 6. Made it
  concrete: V("cat") = [2, 5], so what is 1 × [2, 5]?
- Q: "1 × [2, 5] = ?" Him: "[2, 5]." Correct. Linking back: with weights 0, 1, 0,
  what does "sat" end up with? (Target: [2, 5], i.e. exactly V of "cat".)
- Q: "Add the lines up: what does 'sat' end up with?" Him: "[2,5]." Correct. He can
  do the weighted sum when it's broken into steps; still needs an unprompted check.
- Q: "With the real weights, which word's V will 'sat' look most like?" Him:
  "cat." Correct.
- Unprompted chain: "Fill boxes 1-3." Him: "q, k, q*k, softmax, input*v." Boxes
  1 (Q·K) and 2 (softmax) right. Box 3 wrong: "input × V" makes the V's but leaves
  out the weights and the adding up. Same gap as before; misconception 2 is only
  partly fixed. Probe: in box 3, where do the softmax weights go?
- Q: "In box 3, where do the weights from box 2 go?" Him: "input * v, add up the
  weights for the last token." Closer, but he adds the weights, not the weighted
  V's. Probe: 0.1 + 0.7 + 0.2 = 1, a single number. Can that be the new vector?
- Q: "Can the single number 1 be the new vector?" Him: "no we multiply with the
  weight then add up." Correct. The chain is now complete, though reached with
  help: B3 raised to 3/5. Misconception 2 is mostly fixed; needs an unprompted
  re-check next session.
- He added "and the vectors", read as completing step 3: each weight multiplies
  its V vector. Confirmed, and the softmax question was re-asked.
- Softmax challenge: "Scores 2, −1, −1: what goes wrong if you divide each by the
  total?" Him: "it gets negative, so we softmax to get 0-1." Main point right
  (negative weights; softmax gives weights between 0 and 1). Missed that the total
  is 0. Probe: what is the total here, and can you divide by it?
- Q: "What's the total here, and can you divide by it?" Him: "total is 0 you
  cannot divide." Correct. Softmax challenge passed.
- Q: "Mask before softmax or after?" Him: "before after softmax." Unsure. Probe by
  trying "after": weights 0.1, 0.7, 0.2, hide "cat" and "sat"; what do the
  remaining weights add up to? (Target: 0.1, not 1, so masking after softmax
  breaks the sum.)
- Q: "Mask after softmax: what do the weights add up to?" Him: "0.1." Correct.
  Asked: so should the mask go before or after softmax?
- Q: "So should the mask go before or after softmax?" Him: "before then, but isnt
  that gonna make some irrelavant token become more relavant?" Correct answer,
  plus a good challenge he raised himself (renormalization). B4 evidence: now 2
  checks (stated unprompted earlier, and reasoned out here with help). Kept at
  2/5 until he resolves his own challenge.
- Q: "Before, cat was 2× the. After masking, how many times bigger?" Him: "more
  than half." True ("cat" holds more than half the weight) but not the ratio.
  Narrowed: 0.67 ÷ 0.33 = ?
- Q: "0.67 ÷ 0.33 = ?" Him: "1/2." Inverted (should be 2). Decimal division may be a
  barrier; switched to a block picture: "the" = 1 block, "cat" = 2 blocks, before
  and after masking. How many "the" blocks fit in "cat"?
- Blocks: "After masking, how many 'the's fit inside 'cat'?" Him: "2." Correct; the
  block picture worked. Asked him to answer his own challenge: does masking
  change which visible word is most relevant?
- Q: "Did the mask make a less relevant word more relevant than 'cat'?" Him: "cat
  is more relavent but 'the' is also more relavant." Correct and precise: both
  visible words gain weight, the order stays. He resolved his own challenge.
  B4 raised to 3/5.
- Q: "What score would a future word need to get weight 0?" Him: "-inf." Correct,
  unprompted. The mask is understood end to end.
- Mon Dec 7: Q: "With 100 numbers instead of 2, do scores get bigger or smaller?"
  Him: "Bigger." Correct.
- Q: "When scores get big, what happens to how softmax shares the weight?" Him:
  "Softmax." Doesn't answer it; maybe a voice slip or he lost the thread. Re-asked
  narrower: in the big-score row, which word gets almost all the weight?
- Q: "In the big-score row, which word gets almost all the weight?" Him: "It
  squises the weight to 0-1." True of softmax in general, but it misses the
  question. Third miss on step 2, so the tutor explained it directly: big scores
  make softmax give almost everything to the top word. Re-test pending.
- Re-test: "If 'the' gets almost 0 weight, how much of V('the') ends up in the new
  vector?" Him: "0." Correct.
- Q: "What could we do to the scores before softmax to stop one word taking
  all?" Him: "Idk we add masks?" Miss (a mask hides words; it doesn't blend them).
  Narrowed: how do you turn 20, 10 into 2, 1?
- Q: "What math turns 20, 10 into 2, 1?" Him: "Idk division?" Correct, if unsure.
  Named it: the transformer divides the scores by √d_k (the square root of how many
  numbers are in K).
- Unprompted recap, 5 boxes. Him: "Q*k, divided by sqrt of d, softmax, input * v,
  q*k*v." Boxes 1-3 right (Q·K, ÷√d, softmax). Mask left out. Box 4 "input × V"
  is the making of V, fine as prep. Box 5 "q*k*v" is wrong: misconception 2 came
  back unprompted, even though he got the weighted sum right with help earlier.
  B3 stays at 3/5. Probe: what should box 5 do with the softmax weights?
- Q: "What should box 5 do with the softmax weights?" Him: "Weights * v." Right,
  but the adding up is missing again. Probe: three weighted V's, then what?
- Q: "Three weighted V's: what's the last step to get one vector?" Him: "Add them
  up." Correct.
- Stopped on the pending question above.
