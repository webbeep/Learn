# Fact sheet: the feed-forward (FFN) layer

Delivered to Ricky on Dec 5, 2026, 7:29 PM ET. Sources are the papers and the
GPT-2 code; anything short of that is marked. This is the tutor's reference for
checking facts. Teach it through questions, not by reading it out.

## 1. Structure

Vaswani et al. (2017), section 3.3, define a position-wise network: two linear maps
with a ReLU between them.

    FFN(x) = max(0, x W1 + b1) W2 + b2

- Base model: d_model = 512 and d_ff = 2048, so the inner width is 4x.
- With x as a row vector, W1 is 512 x 2048 and W2 is 2048 x 512.
- The same W1 and W2 are used at every position. Each layer has its own copy.
- The paper also describes it as two convolutions with kernel size 1.

GPT-3 (Brown et al., 2020, Table 2.1) states the rule directly: d_ff = 4 · d_model.
For the 175B model that is 12288 -> 49152 -> 12288.

**Activation functions differ between models:**
- Original transformer: ReLU, as in the formula above.
- GPT-2: the paper says the model largely follows GPT (2018) and doesn't name the
  activation. The released `model.py` uses the tanh approximation of GELU,
  `0.5 x (1 + tanh( sqrt(2/π) (x + 0.044715 x³) ))`, and sets the inner width to
  `nx*4`.
- GPT-3: the paper says the architecture is GPT-2's except for the attention
  pattern, and states the 4x width. It doesn't restate the activation, so GELU is
  inherited from the GPT-2 code rather than stated in the paper.
- SwiGLU (Shazeer, 2020) uses three matrices, not two:

      FFN(x) = (Swish1(x W) ⊗ x V) W2,    Swish1(x) = x · σ(x)  (SiLU)

  The same paper defines ReGLU and GEGLU the same way. To match the parameter count
  of a two-matrix 4d layer, Shazeer cuts the hidden width by 2/3.
- LLaMA (Touvron et al., 2023) uses SwiGLU with hidden size (2/3) · 4d. Rounding
  that up to a multiple of 256 (so d = 4096 gives 11008) comes from the released
  code, not from that sentence in the paper.

Biases appear in the 2017 formula and in the GPT-2 code. Shazeer's GLU variants
drop them. **Don't teach biases as required.**

## 2. What it does at one position

The same function runs independently on each token's vector. Positions do not mix
inside the FFN, and the weights don't depend on which other tokens are present.
Mixing across positions is attention's job. The FFN applies a nonlinear map to
the vector already at that position, then a residual add writes the result back
into the same position.

## 3. The key-value memory reading

Geva, Schuster, Berant and Levy (EMNLP 2021) write the layer, biases omitted, as

    FF(x) = f(x Kᵀ) V

and compare it to a neural memory, softmax(x Kᵀ) V. The difference they stress: the
transformer uses ReLU (or another f), not softmax. So the hidden units are
unnormalized, nonnegative coefficients, and many are zero. The hidden width equals
the number of memory cells.

The model they studied: Baevski and Auli (2019), 16 layers, WikiText-103,
d = 1024, d_m = 4096.
- They sampled 10 keys per layer. Experts found human-recognizable patterns in the
  strongest trigger prefixes, about 3.6 patterns per key on average.
- Lower layers leaned toward shallow patterns and upper layers toward semantic ones.
- A value is a d-dimensional vector. No distribution over the vocabulary is stored
  as such. They form one with softmax(v E), using the output embedding E, and call
  this conversion naive because it assumes every layer shares the output embedding
  space.
- That distribution agrees with the next token of a trigger example more clearly in
  the upper layers than in the lower ones.
- The layer's output is a sum of coefficient-weighted value vectors, which the
  residual path then keeps refining.

Treat this as a supported reading of that one model, not as proof that every cell
in every GPT stores one fact.

## 4. Training: where the patterns live

The FFN weights are ordinary parameters. They're trained by backprop on the
language-model loss, with the same objective and optimizer step as the rest of the
network. Nothing writes separately into a memory table. What persists is the two
matrices: in Geva's layout the keys are the first matrix and the values are the
second, shared by every position. The coefficient vector is recomputed from the
current token's input; it is not the stored memory.

## 5. Misconceptions to watch for

- **The inner width doesn't have to be 4x.** That was the choice in 2017 and in
  GPT-2/GPT-3. SwiGLU models often use about (8/3)d, and PaLM kept 4d even with the
  extra matrix.
- **SwiGLU isn't "ReLU swapped out inside the same two matrices".** The gate is a
  third matrix.
- **The memory reading isn't a softmax lookup.** A dead ReLU unit contributes
  nothing.
- **One hidden unit isn't one fact.** Geva's own sample averaged several patterns
  per key.
- **A value isn't a token id or a calibrated probability.** The vocabulary ranking
  is a projection the authors chose for inspection, and it is weaker evidence in
  lower layers.
- **The FFN isn't a small side path.** With d_ff = 4d and biases ignored, its two
  matrices hold 8d² weights, against 4d² for a full attention block. That's the
  "about two-thirds of the parameters" figure Geva cites.

## Uncertain or easy to overclaim

- These papers don't derive why 4x is best. It's an empirical setting.
- Which activation wins depends on the rest of the training setup. Shazeer found
  GEGLU and SwiGLU helped under a matched parameter budget on T5. That isn't a
  universal ranking.
- "This neuron stores this fact" doesn't survive superposition: later
  interpretability work finds that many units respond to several unrelated
  features. Geva did not claim the opposite.
