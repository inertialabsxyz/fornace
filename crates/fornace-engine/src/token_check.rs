//! The sampler's choice at each position of a known token sequence.
//!
//! [`Engine::check_tokens`] runs one prefill of a prompt and a claimed
//! output, and lets the sampler of the engine choose at each output
//! position. So it checks an output without the decode loop.

use candle_core::{DType, Tensor};
use candle_transformers::generation::LogitsProcessor;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

use crate::{Engine, Error, GenerateOptions, HiddenStage, Result, with_penalty};

/// The sampler's choice at one output position.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PositionCheck {
    /// The token that the sampler draws after the claimed tokens before it.
    pub drawn: u32,
    /// The number of tokens with a larger logit than the claimed token,
    /// after the repeat penalty. 0 is the top token.
    pub rank: usize,
    /// How far the claimed token is from the choice of the sampler. 0 if
    /// the sampler draws it.
    ///
    /// - Greedy: the largest logit minus the logit of the claimed token. It
    ///   can be 0 for a token that is not drawn, if the two are equal.
    /// - Seeded: the distance, as a probability, from the random draw to
    ///   the nearest edge of the claimed token's range. The ranges are in
    ///   the order of the token IDs, so a small distance does not show that
    ///   the claimed token is probable. `rank` shows that.
    pub margin: f64,
}

/// The sampler's choices for a claimed output. See [`Engine::check_tokens`].
#[derive(Debug, Clone, PartialEq)]
pub struct TokenCheck {
    /// One entry for each claimed token, in order.
    pub positions: Vec<PositionCheck>,
    /// The token that the sampler draws after the last claimed token.
    pub next: u32,
    /// `next` is an end-of-sequence token.
    pub next_is_eos: bool,
}

/// Gets the values of the forward pass of
/// [`Engine::check_tokens_with_hook`]. It cannot change them.
pub trait TraceHook {
    /// The hidden states of one stage: `values` is `[seq, hidden]`, row by
    /// row, for each position of the prompt and the output. The stages come
    /// in order: the embedding, each layer, the last norm. BF16 converts to
    /// `f32` exactly.
    fn on_hidden(&mut self, stage: HiddenStage, values: &[f32], hidden: usize);
    /// The logits that the sampler draws output token `index` from, before
    /// the repeat penalty. The last `index` is the number of output tokens:
    /// the logits after the output.
    fn on_logits(&mut self, index: usize, logits: &[f32]);
}

/// One row of [`Engine::output`].
#[derive(Debug, Clone, PartialEq)]
pub struct RowOutput {
    /// The output of the last norm.
    pub norm: Vec<f32>,
    /// The logits, before the repeat penalty.
    pub logits: Vec<f32>,
}

impl Engine {
    /// Runs one prefill of `prompt` and `output`, and gives the choice of
    /// the sampler of `options` at each position of `output`. The sampler
    /// sees the claimed tokens as its context, so a wrong token does not
    /// change the check of the tokens before it.
    ///
    /// A decode step and a prefill can give different logits on Metal. So a
    /// token of a correct output can differ from the drawn token. `options`
    /// are the settings of the generation. `max_new_tokens` and
    /// `ignore_eos` are not used.
    pub fn check_tokens(
        &mut self,
        prompt: &[u32],
        output: &[u32],
        options: &GenerateOptions,
    ) -> Result<TokenCheck> {
        self.check(prompt, output, options, None)
    }

    /// [`Engine::check_tokens`] with a [`TraceHook`]. The hook copies the
    /// values of each stage to the CPU, which takes time.
    pub fn check_tokens_with_hook(
        &mut self,
        prompt: &[u32],
        output: &[u32],
        options: &GenerateOptions,
        hook: &mut dyn TraceHook,
    ) -> Result<TokenCheck> {
        self.check(prompt, output, options, Some(hook))
    }

    /// Runs one layer on the hidden states of a sequence from position 0,
    /// and gives its output. `values` is `[seq, hidden]`, row by row, as
    /// [`TraceHook::on_hidden`] gives it: `Residual(layer)` in, and
    /// `Residual(layer + 1)` out. The K and V of the layer come from
    /// `values`. This empties the KV cache.
    pub fn run_layer(&mut self, layer: usize, values: &[f32], hidden: usize) -> Result<Vec<f32>> {
        let layers = self.model.num_layers();
        if layer >= layers {
            return Err(Error::LayerOutsideModel { layer, layers });
        }
        let xs = self.hidden_tensor(values, hidden)?;
        let seq = values.len() / hidden;
        self.reset_kv_cache(1, 0, seq);
        let out = self.model.run_layer(layer, &xs)?;
        let out = out.to_dtype(DType::F32)?.flatten_all()?.to_vec1()?;
        // The other layers have no positions.
        self.reset_kv_cache(1, 0, seq);
        Ok(out)
    }

    /// The embedding of `ids`, `[seq, hidden]`, row by row: `Residual(0)` of
    /// a trace of these tokens.
    pub fn embed(&self, ids: &[u32]) -> Result<Vec<f32>> {
        if let Some(&id) = ids.iter().find(|&&id| id as usize >= self.vocab_size) {
            return Err(Error::TokenOutsideVocab {
                id,
                vocab: self.vocab_size,
            });
        }
        let input = Tensor::new(ids, &self.device)?.unsqueeze(0)?;
        let xs = self.model.embed(&input)?.to_dtype(DType::F32)?;
        Ok(xs.flatten_all()?.to_vec1()?)
    }

    /// The output of the last norm, and the logits, for rows of the last
    /// residual stream. `values` is `[rows, hidden]`, row by row. The rows
    /// do not need to be neighbours: each row gives its own output.
    pub fn output(&self, values: &[f32], hidden: usize) -> Result<Vec<RowOutput>> {
        let xs = self.hidden_tensor(values, hidden)?;
        let norm = self.model.last_norm(&xs)?.squeeze(0)?;
        // One row for each `lm_head` call, as in `check`.
        (0..values.len() / hidden)
            .map(|i| {
                let row = norm.narrow(0, i, 1)?;
                let logits = self.model.lm_head(&row)?.to_dtype(DType::F32)?;
                Ok(RowOutput {
                    norm: row.to_dtype(DType::F32)?.flatten_all()?.to_vec1()?,
                    logits: logits.flatten_all()?.to_vec1()?,
                })
            })
            .collect()
    }

    /// `values` as `[1, rows, hidden]`.
    fn hidden_tensor(&self, values: &[f32], hidden: usize) -> Result<Tensor> {
        if hidden == 0 || values.is_empty() || !values.len().is_multiple_of(hidden) {
            return Err(Error::HiddenShape {
                values: values.len(),
                hidden,
            });
        }
        let rows = values.len() / hidden;
        Ok(Tensor::from_slice(values, (1, rows, hidden), &self.device)?)
    }

    fn check(
        &mut self,
        prompt: &[u32],
        output: &[u32],
        options: &GenerateOptions,
        mut hook: Option<&mut dyn TraceHook>,
    ) -> Result<TokenCheck> {
        if prompt.is_empty() || output.is_empty() {
            return Err(Error::EmptyTokenCheck);
        }
        let ids = [prompt, output].concat();
        if let Some(&id) = ids.iter().find(|&&id| id as usize >= self.vocab_size) {
            return Err(Error::TokenOutsideVocab {
                id,
                vocab: self.vocab_size,
            });
        }
        self.reset_kv_cache(1, 0, ids.len());
        let input = Tensor::new(&ids[..], &self.device)?.unsqueeze(0)?;
        let hidden = match hook.as_mut() {
            None => self.model.hidden_states(&input, 0)?,
            Some(hook) => {
                let mut on_hidden = |stage, xs: &Tensor| {
                    let (_, _, hidden) = xs.dims3()?;
                    let values = xs.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
                    hook.on_hidden(stage, &values, hidden);
                    Ok(())
                };
                self.model
                    .hidden_states_with_hook(&input, 0, &mut on_hidden)?
            }
        }
        .squeeze(0)?;

        let mut sampler = options.sampler();
        let mut rng = StdRng::seed_from_u64(options.seed);
        let mut positions = Vec::with_capacity(output.len());
        let mut next = 0;
        // Position i of the output comes from the logits before it. The last
        // logits give the token after the output.
        let first = prompt.len() - 1;
        // One row for each `lm_head` call: a copy of one row of a larger
        // tensor to the CPU copies the whole tensor.
        for i in 0..=output.len() {
            let row = hidden.narrow(0, first + i, 1)?;
            let logits = self.model.lm_head(&row)?.to_dtype(DType::F32)?.squeeze(0)?;
            if let Some(hook) = hook.as_mut() {
                hook.on_logits(i, &logits.to_vec1::<f32>()?);
            }
            // The first token has no repeat penalty.
            let logits = match i {
                0 => logits,
                _ => with_penalty(&logits, &output[..i], options.repeat_penalty)?,
            };
            let (drawn, probs) = draw(&mut sampler, &logits)?;
            let seeded = match options.temperature {
                None => None,
                Some(_) => {
                    let seeded = SeededDraw::new(&probs, rng.random());
                    if seeded.token() != drawn {
                        return Err(Error::DrawMismatch {
                            sampler: drawn,
                            copy: seeded.token(),
                        });
                    }
                    Some(seeded)
                }
            };
            let Some(&claimed) = output.get(i) else {
                next = drawn;
                continue;
            };
            let values = logits.to_vec1::<f32>()?;
            let claimed_logit = values[claimed as usize];
            positions.push(PositionCheck {
                drawn,
                rank: values.iter().filter(|&&v| v > claimed_logit).count(),
                margin: match seeded {
                    None => {
                        let max = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                        (max - claimed_logit) as f64
                    }
                    Some(seeded) => seeded.distance(claimed),
                },
            });
        }
        Ok(TokenCheck {
            positions,
            next,
            next_is_eos: self.eos_ids().contains(&Some(next)),
        })
    }
}

/// The token of the sampler, and its probabilities. A greedy sampler has
/// none.
fn draw(sampler: &mut LogitsProcessor, logits: &Tensor) -> candle_core::Result<(u32, Vec<f32>)> {
    let mut probs = Vec::new();
    let token = sampler.sample_f(logits, |p| probs = p.to_vec())?;
    Ok((token, probs))
}

/// A copy of one draw of `LogitsProcessor`, which keeps its random generator
/// private. It must give the token of the sampler. [`Engine::check_tokens`]
/// compares them.
struct SeededDraw {
    /// The end of the range of each token. The last one is the total.
    ends: Vec<f32>,
    draw: f32,
}

impl SeededDraw {
    /// `random` is the next `u32` of the generator. The arithmetic is that
    /// of `WeightedIndex<f32>` in `rand` 0.9.
    fn new(probs: &[f32], random: u32) -> Self {
        let mut total = 0f32;
        let ends: Vec<f32> = probs
            .iter()
            .map(|p| {
                total += p;
                total
            })
            .collect();
        let unit = f32::from_bits((random >> 9) | 0x3f80_0000) - 1.0;
        SeededDraw {
            ends,
            draw: unit * total,
        }
    }

    fn token(&self) -> u32 {
        let last = self.ends.len() - 1;
        self.ends[..last].partition_point(|end| *end <= self.draw) as u32
    }

    /// The distance from the draw to the range of `token`, as a probability.
    fn distance(&self, token: u32) -> f64 {
        let token = token as usize;
        if self.token() as usize == token {
            return 0.0;
        }
        let total = f64::from(self.ends[self.ends.len() - 1]);
        let start = if token == 0 {
            0.0
        } else {
            f64::from(self.ends[token - 1])
        };
        let end = f64::from(self.ends[token]);
        let draw = f64::from(self.draw);
        (start - draw).max(draw - end).max(0.0) / total
    }
}

#[cfg(test)]
mod tests {
    use candle_core::{Device, Tensor};
    use candle_transformers::generation::Sampling;

    use super::*;

    #[test]
    fn the_copy_of_the_draw_gives_the_token_of_the_sampler() {
        let values: Vec<f32> = (0..1000).map(|i| ((i * 37) % 101) as f32 / 20.0).collect();
        let logits = Tensor::new(values, &Device::Cpu).unwrap();
        for seed in 0..4 {
            let sampling = Sampling::All { temperature: 0.8 };
            let mut sampler = LogitsProcessor::from_sampling(seed, sampling);
            let mut rng = StdRng::seed_from_u64(seed);
            for _ in 0..200 {
                let (token, probs) = draw(&mut sampler, &logits).unwrap();
                assert_eq!(SeededDraw::new(&probs, rng.random()).token(), token);
            }
        }
    }

    #[test]
    fn the_distance_is_to_the_nearest_edge_and_zero_for_the_drawn_token() {
        // The ranges are [0, 0.25), [0.25, 0.5), [0.5, 1). The draw is 0.5.
        let seeded = SeededDraw::new(&[0.25, 0.25, 0.5], 1 << 31);
        assert_eq!(seeded.token(), 2);
        assert_eq!(seeded.distance(2), 0.0);
        assert_eq!(seeded.distance(1), 0.0);
        assert_eq!(seeded.distance(0), 0.25);
    }
}
