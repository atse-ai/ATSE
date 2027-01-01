//! Continuous batching (docs/SERVING_PLAN.md step 4, 2026-12-12): many users on one [`Engine`].
//!
//! Users join with [`Scheduler::submit`] and leave when they finish or are cancelled, between steps. Each
//! [`Scheduler::step`]:
//! 1. reads waiting prompts in chunks, shortest first, up to `prefill_budget` tokens per step (a long prompt is read over
//!    several steps, so the users already generating keep getting tokens); a prompt's last chunk gives its first token;
//! 2. runs one batched decode step ([`Engine::decode_batch_sample`]) for every user that is generating, at most
//!    `max_batch` rows per launch, each with its own sampling.
//!
//! Every user's KV cache / recurrent state is its own [`SeqState`]; the engine's own active sequence is left as it was.
//!
//! Prompt-prefix cache (A4, 2026-12-12; `prefix_cap` > 0): copies of a user's state after some prompt tokens, kept
//! after the user leaves. A new prompt that starts with a kept prefix copies that state and reads only the rest
//! (a chat's next turn, the same system prompt for many users). States are kept at the end of each prompt and where a
//! new prompt parts from a kept or running one (at least `prefix_min` tokens in common); a hybrid model's recurrent
//! state exists only at those exact positions. Least recently used states go first, also when a new user needs
//! VRAM.
//! 12-20: in a chat prompt ([`Scheduler::turn_token`]) the state is kept before the last turn opener, not at the end: the
//! next turn's prompt shows this reply's header differently (without an empty thinking block), so a state at the end never
//! fits it. The state of a chat's newer turn takes the place of the older one.
//!
//! 12-20: waiting prompts with the fewest tokens left are read first, so a short question does not wait behind long
//! documents; a prompt passed over MAX_PASSED times goes first.
//!
//! Paged KV (A4, 2026-12-12; hybrid models): a user's caches start at its prompt's length (in KV_PAGE steps) and grow
//! as it generates, instead of holding the whole context from the start. When VRAM is short for a growth, kept
//! prefix states are dropped first; then the user waits (skips steps) until another one ends; if every generating
//! user is waiting, the newest one is parked (12-20): its caches are freed and it reads its prompt and what it wrote
//! again once another user has ended. Only a user alone on the card ends early (Finish::Length).

use std::collections::VecDeque;

use crate::engine::{BatchSampler, Engine, SeqState, MAX_BATCH};
use crate::{AntiLoop, Result, RuntimeError, Sampling};

/// M1.4: prompt tokens per mixed step at most (ATSE_BATCH_MIX_BUDGET, default 512): a bigger chunk makes every
/// generating user wait longer for its next token (9B hybrid model, 64 users: 512 -> p95 gap 122 ms, 256 -> 74 ms, 128 -> 46 ms,
/// with slower first tokens).
fn mix_budget() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("ATSE_BATCH_MIX_BUDGET").ok().and_then(|v| v.parse().ok()).filter(|&v| v > 0).unwrap_or(512))
}

/// M1.4 (2026-12-12): prompts ride along decode steps (opt-in ATSE_BATCH_MIX=1). Off by default: measured on a 9B hybrid model
/// (RTX 5070 Ti) it does not pay: 64 users arriving with 512-token prompts 676 (off) vs 655 tok/s, 64 users joining at
/// once 2,665 vs 2,059 (prompt reading is compute-bound, so the shared weight reads save little, and the per-step
/// prompt budget slows admission).
fn mix_env() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("ATSE_BATCH_MIX").is_ok_and(|v| v == "1"))
}

/// P1 (2026-12-13): the waiting prompts of a step are read together in one pass ([`Engine::prefill_batch`]) instead
/// of one pass per prompt, as vLLM / SGLang chunked prefill does (default on; ATSE_BATCH_PACK=0 = one pass each).
/// Measured before (9B hybrid model, 8 chat users arriving together, 130 of 149 prompt tokens from the prefix cache): the 8
/// passes of ~19 tokens took 135-350 ms before the last user's first token.
fn pack_env() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("ATSE_BATCH_PACK").map(|v| v != "0").unwrap_or(true))
}

/// Per-request generation settings.
#[derive(Clone, Debug)]
pub struct GenParams {
    pub sampling: Sampling,
    pub max_new: usize,
    /// Token ids that end the reply (the model's EOS ids are not added automatically).
    pub stop: Vec<u32>,
    pub anti_loop: AntiLoop,
}

/// Why a request ended.
#[derive(Clone, Debug, PartialEq)]
pub enum Finish {
    /// A stop token (included in the events).
    Stop,
    /// `max_new` tokens, or the engine's context (`max_tokens`) is full.
    Length,
    Cancelled,
}

/// One step's output for one request: a new token and / or the end of the request.
#[derive(Clone, Debug, PartialEq)]
pub struct Event {
    pub id: u64,
    pub token: Option<u32>,
    pub finish: Option<Finish>,
}

struct Req {
    id: u64,
    seq: SeqState,
    prompt: Vec<u32>,
    fed: usize,
    /// Next input token (the last sampled one) once the prompt is read.
    next: Option<u32>,
    produced: usize,
    params: GenParams,
    sampler: BatchSampler,
    /// Tokens to emit next instead of sampling (e.g. a thinking budget's closing text), see [`Scheduler::force`].
    forced: VecDeque<u32>,
    /// Prompt tokens copied from the prefix cache.
    cached: usize,
    /// Prompt position at which to keep a copy of the state (prefix shared with another prompt).
    save_at: Option<usize>,
    /// (leader id, prefix length): an earlier request that shares this prompt's first tokens keeps its state there;
    /// this one waits for it and copies it instead of reading the same tokens again.
    follow: Option<(u64, usize)>,
    /// A7 speculative decoding: tokens to read again before `next` (the cache was set back after a rejected draft)
    refeed: Vec<u32>,
    /// A7: the MTP head's drafts after `next` (more than one only while a single user generates)
    draft: Vec<u32>,
    /// 12-20: tokens generated since the prompt (or since it was last parked): read again after parking
    gen: Vec<u32>,
    /// 12-20: waiting without caches for VRAM; holds how many users ran when it was parked (it returns when fewer do)
    parked: Option<usize>,
    /// 12-20: a chat prompt: its state is kept at `turn_at` (None: nothing new worth keeping), never at its end
    chat: bool,
    turn_at: Option<usize>,
    /// 12-20: the kept state this prompt started from
    from: Option<u64>,
    /// 12-20: steps in which other prompts were read and this one was not
    passed: u32,
}

impl Req {
    /// Tokens of the prompt to read now, at most `budget`: not past a position where the state is to be kept.
    fn chunk(&self, budget: usize) -> usize {
        let stops = [self.save_at, self.turn_at];
        let next = stops.into_iter().flatten().filter(|&at| at > self.fed).min().unwrap_or(self.prompt.len());
        budget.min(next - self.fed)
    }

    fn reading(&self) -> bool {
        self.fed < self.prompt.len() && self.parked.is_none()
    }
}

/// A kept prompt prefix and the state after it.
struct Kept {
    tokens: Vec<u32>,
    seq: SeqState,
    tick: u64,
    /// times a request copied this state (a shared system prompt is reused; one user's whole prompt usually not)
    hits: u32,
    id: u64,
    /// 12-20: kept at the end of a chat's turn: its own next turn is the one expected reuse
    turn: bool,
}

/// 12-20: a prompt passed over this often goes before shorter ones (~20 s of reading on a 9B model).
const MAX_PASSED: u32 = 64;

fn common_len(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

fn is_no_vram(e: &RuntimeError) -> bool {
    e.to_string().contains("not enough GPU memory")
}

/// Continuous-batching scheduler over one engine.
pub struct Scheduler {
    next_id: u64,
    reqs: VecDeque<Req>,
    /// Prompt tokens read per step, over all waiting users.
    pub prefill_budget: usize,
    /// Rows per batched decode launch (1..=[`MAX_BATCH`], at most the engine's prefill_chunk).
    pub max_batch: usize,
    /// Prompt-prefix cache: states kept at most (0 = off).
    pub prefix_cap: usize,
    /// Shortest shared prefix worth keeping a state for.
    pub prefix_min: usize,
    /// 12-20: the token that opens a chat turn (`<|im_start|>`); None for models without one.
    pub turn_token: Option<u32>,
    kept: Vec<Kept>,
    tick: u64,
    /// Prompt tokens served from the prefix cache, over all requests.
    pub cached_total: u64,
    /// A7 (2026-12-12): speculative decoding with the model's MTP head (one draft per user and step; 0 = off). Set it
    /// with [`Scheduler::set_spec`] before requests arrive (their sequences then get an MTP cache).
    pub spec_k: usize,
    /// A7: drafts only while at most this many users generate (above, the batched step is already efficient)
    pub spec_max_users: usize,
    /// A7: drafts made / accepted, over all requests
    pub spec_drafted: u64,
    pub spec_accepted: u64,
    /// 12-20: steps taken; every LOAN_STEPS-th looks at the VRAM lent to experts (Engine::moe_loans_fill)
    steps: u64,
}

const LOAN_STEPS: u64 = 64;

/// 12-21: requests served at the same time at most.
pub const MAX_USERS: usize = 8;

impl Scheduler {
    pub fn new(prefill_budget: usize, max_batch: usize) -> Scheduler {
        Scheduler { next_id: 1, reqs: VecDeque::new(), prefill_budget: prefill_budget.max(1),
                    max_batch: max_batch.clamp(1, MAX_USERS), prefix_cap: 0, prefix_min: 64, turn_token: None, kept: Vec::new(), tick: 0,
                    cached_total: 0, spec_k: 0, spec_max_users: 1, spec_drafted: 0, spec_accepted: 0, steps: 0 }
    }

    /// A7: turn MTP speculative decoding on (k >= 1 drafts per step; up to 3 while one user generates, 1 each from two users) or off (0); returns the k in
    /// effect (0 when the model has no MTP head). New sequences get their own MTP cache while it is on.
    pub fn set_spec(&mut self, engine: &mut Engine, k: usize, max_users: usize) -> usize {
        self.spec_k = if engine.set_mtp_seqs(k > 0) { k.min(3) } else { 0 };
        self.spec_max_users = max_users;
        self.spec_k
    }

    /// States in the prefix cache.
    pub fn kept(&self) -> usize {
        self.kept.len()
    }

    /// Prompt tokens of request `id` that came from the prefix cache (None: unknown or finished).
    pub fn cached(&self, id: u64) -> Option<usize> {
        self.reqs.iter().find(|r| r.id == id).map(|r| r.cached)
    }

    /// Drop every kept state (their VRAM goes back to the engine's pool).
    pub fn clear_prefix_cache(&mut self) {
        self.kept.clear();
    }

    /// A new sequence holding `cap` positions; when VRAM is short, kept prefix states are dropped (least recently
    /// used first) to make room.
    fn alloc_seq(&mut self, engine: &Engine, cap: usize) -> Result<SeqState> {
        loop {
            match engine.new_seq_cap(cap) {
                Err(e) if is_no_vram(&e) && !self.kept.is_empty() => Self::drop_lru(&mut self.kept),
                r => return r,
            }
        }
    }

    /// Drop a kept state: never-reused ones first, least recently used within each group. (12-13: with plain LRU, 8
    /// chat users filled the default 8 slots with their whole prompts and pushed out the shared system part.)
    fn drop_lru(kept: &mut Vec<Kept>) {
        if let Some(i) = (0..kept.len()).min_by_key(|&i| (kept[i].hits > kept[i].turn as u32, kept[i].tick)) {
            kept.swap_remove(i);
        }
    }

    /// Make `seq` hold `tokens` positions; false when there is no VRAM for it even after dropping every kept state.
    fn ensure_cap(kept: &mut Vec<Kept>, engine: &Engine, seq: &mut SeqState, tokens: usize) -> Result<bool> {
        loop {
            match engine.grow_seq(seq, tokens) {
                Ok(()) => return Ok(true),
                Err(e) if is_no_vram(&e) && !kept.is_empty() => Self::drop_lru(kept),
                Err(e) if is_no_vram(&e) => return Ok(false),
                Err(e) => return Err(e),
            }
        }
    }

    /// After a piece of `r`'s prompt was read: keep a copy of its state if this is a position for it (see the module
    /// docs), unless that prefix is kept already; never fails the request (no VRAM for it: nothing is kept).
    fn keep(kept: &mut Vec<Kept>, tick: &mut u64, cap: usize, engine: &Engine, r: &Req) -> Result<()> {
        let turn = r.turn_at == Some(r.fed);
        let end = r.fed == r.prompt.len() && !r.chat;
        if cap == 0 || !(turn || end || r.save_at == Some(r.fed)) {
            return Ok(());
        }
        let (tokens, seq) = (&r.prompt[..r.fed], &r.seq);
        *tick += 1;
        if let Some(k) = kept.iter_mut().find(|k| k.tokens == tokens) {
            k.tick = *tick;
            return Ok(());
        }
        // this chat's state of the turn before, which nobody else has used, makes room
        if let Some(i) = kept.iter().position(|k| turn && Some(k.id) == r.from && k.turn && k.hits <= 1) {
            kept.swap_remove(i);
        }
        if kept.len() >= cap {
            Self::drop_lru(kept);
        }
        // a kept state holds just its prefix (paged KV)
        let mut copy = match engine.new_seq_cap(tokens.len()) {
            Ok(s) => s,
            Err(e) if is_no_vram(&e) => return Ok(()),
            Err(e) => return Err(e),
        };
        engine.copy_seq(seq, &mut copy)?;
        kept.push(Kept { tokens: tokens.to_vec(), seq: copy, tick: *tick, hits: 0, id: *tick, turn });
        Ok(())
    }

    /// Requests not finished yet (reading their prompt or generating).
    pub fn active(&self) -> usize {
        self.reqs.len()
    }

    /// Queue a request; its sequence state is allocated now (an error when it does not fit in free VRAM).
    pub fn submit(&mut self, engine: &Engine, prompt: Vec<u32>, params: GenParams) -> Result<u64> {
        if prompt.is_empty() {
            return Err(RuntimeError::Input("submit: empty prompt".into()));
        }
        if prompt.len() + 1 > engine.max_tokens() {
            return Err(RuntimeError::Input(format!(
                "submit: prompt of {} tokens does not fit max_tokens {}", prompt.len(), engine.max_tokens())));
        }
        engine.validate(&prompt)?;
        if self.reqs.len() >= MAX_USERS {
            return Err(RuntimeError::Unsupported(format!("this engine serves up to {MAX_USERS} requests at the same time")));
        }
        // a parked user goes first: the caller queues this one, as for any request without room
        if self.reqs.iter().any(|r| r.parked.is_some()) {
            return Err(RuntimeError::Unsupported("not enough GPU memory for another user: one is waiting already".into()));
        }
        if self.reqs.is_empty() {
            engine.moe_loans_fill()?;        // between answers only
            engine.moe_follow_reset()?;
        }
        // paged KV: room for the prompt and the first generated token; it grows from there
        let mut seq = self.alloc_seq(engine, prompt.len() + 1)?;
        let (mut fed, mut save_at, mut follow, mut from, mut turn) = (0, None, None, None, None);
        if self.prefix_cap > 0 {
            // the longest kept prefix of this prompt (at least one prompt token is left to read: its logits)
            let best = (0..self.kept.len())
                .filter(|&i| self.kept[i].tokens.len() < prompt.len() && prompt.starts_with(&self.kept[i].tokens))
                .max_by_key(|&i| self.kept[i].tokens.len());
            if let Some(i) = best {
                self.tick += 1;
                self.kept[i].tick = self.tick;
                self.kept[i].hits += 1;
                engine.copy_seq(&self.kept[i].seq, &mut seq)?;
                fed = self.kept[i].tokens.len();
                from = Some(self.kept[i].id);
                self.cached_total += fed as u64;
            }
            // where this prompt parts from a kept or running prompt: keep the state there for the next ones
            let shared = self.kept.iter().map(|k| k.tokens.as_slice())
                .chain(self.reqs.iter().map(|r| r.prompt.as_slice()))
                .map(|t| common_len(t, &prompt))
                .filter(|&n| n > fed && n >= self.prefix_min && n < prompt.len())
                .max();
            save_at = shared;
            // a request already here that has not read that far yet: let it keep the state, and copy it from there
            if let Some(n) = shared {
                let min = self.prefix_min;
                if let Some(lead) = self.reqs.iter_mut()
                    .filter(|r| r.follow.is_none() && r.fed < n && common_len(&r.prompt, &prompt) >= n)
                    .min_by_key(|r| r.id)
                {
                    // the leader keeps the state at n (unless it keeps one at a shorter shared prefix first)
                    if lead.save_at.is_none_or(|at| at <= lead.fed || at > n || at < min) {
                        lead.save_at = Some(n);
                    }
                    if lead.save_at == Some(n) {
                        follow = Some((lead.id, n));
                    }
                }
            }
        }
        if self.prefix_cap > 0 {
            turn = self.turn_token.and_then(|t| prompt.iter().rposition(|&x| x == t)).filter(|&p| p >= self.prefix_min);
        }
        let id = self.next_id;
        self.next_id += 1;
        let sampler = BatchSampler::new(params.sampling, engine.vocab(), &params.anti_loop);
        self.reqs.push_back(Req { id, seq, prompt, fed, next: None, produced: 0, params, sampler,
                                  forced: VecDeque::new(), cached: fed, save_at, follow, refeed: Vec::new(),
                                  draft: Vec::new(), gen: Vec::new(), parked: None, chat: turn.is_some(),
                                  turn_at: turn.filter(|&p| p >= fed + self.prefix_min), from, passed: 0 });
        Ok(id)
    }

    /// End a request now (its state is freed); false when the id is unknown or already finished.
    pub fn cancel(&mut self, id: u64) -> bool {
        match self.reqs.iter().position(|r| r.id == id) {
            Some(i) => {
                self.reqs.remove(i);
                true
            }
            None => false,
        }
    }

    /// Make request `id` emit `tokens` next, one per step, in place of sampled tokens (the token already emitted
    /// stays; these follow it, as the engine's thinking budget does in continue_generate). They count toward
    /// max_new and a stop token among them ends the request. False when the id is unknown or already finished.
    pub fn force(&mut self, id: u64, tokens: &[u32]) -> bool {
        match self.reqs.iter_mut().find(|r| r.id == id) {
            Some(r) => {
                r.forced.extend(tokens.iter().copied());
                true
            }
            None => false,
        }
    }

    /// 12-20: request `id` may only sample tokens `c` allows, from its first token on or once it has generated `after`
    /// (the end of its thinking). Call it directly after [`Scheduler::submit`]. False when the id is unknown.
    pub fn constrain(&mut self, id: u64, c: Box<dyn crate::TokenConstraint>, after: Option<u32>) -> bool {
        match self.reqs.iter_mut().find(|r| r.id == id) {
            Some(r) => {
                r.sampler.constrain(c, after);
                true
            }
            None => false,
        }
    }

    /// 12-20: the order in which waiting prompts are read (indices into `reqs`).
    fn read_order(&self) -> Vec<usize> {
        let mut v: Vec<usize> = (0..self.reqs.len()).filter(|&i| self.reqs[i].reading()).collect();
        v.sort_by_key(|&i| {
            let r = &self.reqs[i];
            let late = r.passed >= MAX_PASSED;
            (!late, if late { 0 } else { r.prompt.len() - r.fed }, r.id)
        });
        v
    }

    /// One scheduling step (see the module docs). Returns the events of this step; finished requests are removed.
    pub fn step(&mut self, engine: &mut Engine) -> Result<Vec<Event>> {
        self.unpark(engine)?;
        let before: Vec<(u64, usize)> = self.reqs.iter().filter(|r| r.reading()).map(|r| (r.id, r.fed)).collect();
        let ev = self.step_run(engine)?;
        let fed = |r: &Req| before.iter().find(|b| b.0 == r.id).map(|b| b.1);
        // (a prompt that ended in this step has left `reqs`)
        let gone = before.iter().any(|b| !self.reqs.iter().any(|r| r.id == b.0));
        if gone || self.reqs.iter().any(|r| fed(r).is_some_and(|f| r.fed > f)) {
            for r in self.reqs.iter_mut() {
                if let Some(f) = fed(r) {
                    r.passed = if r.fed > f { 0 } else { r.passed + 1 };
                }
            }
        }
        for e in &ev {
            if let (Some(tok), Some(r)) = (e.token, self.reqs.iter_mut().find(|r| r.id == e.id)) {
                r.gen.push(tok);
            }
        }
        Ok(ev)
    }

    /// 12-20: parked users return, oldest first, when fewer users run than when they were parked and their text fits
    /// with some room to write (or when nobody else runs).
    fn unpark(&mut self, engine: &Engine) -> Result<()> {
        loop {
            let running = self.reqs.iter().filter(|r| r.parked.is_none()).count();
            let Some(r) = self.reqs.iter_mut().find(|r| r.parked.is_some()) else { return Ok(()) };
            if running > 0 {
                if r.parked.is_some_and(|n| running >= n) {
                    return Ok(());
                }
                let room = r.params.max_new.saturating_sub(r.produced).min(1024);
                let need = (r.prompt.len() + 1 + room).min(engine.max_tokens());
                if !Self::ensure_cap(&mut self.kept, engine, &mut r.seq, need)? {
                    return Ok(());
                }
            }
            r.parked = None;
        }
    }

    /// Every user waits for VRAM: the newest one is parked (its caches freed, its text to be read again later). A user
    /// alone on the card cannot be helped by waiting: it ends.
    fn give_way(&mut self, engine: &Engine, ev: &mut Vec<Event>) -> Result<()> {
        let running = self.reqs.iter().filter(|r| r.parked.is_none()).count();
        let i = (0..self.reqs.len()).filter(|&i| self.reqs[i].parked.is_none()).max_by_key(|&i| self.reqs[i].id)
            .expect("a waiting user");
        if running < 2 {
            let r = self.reqs.remove(i).expect("index");
            ev.push(Event { id: r.id, token: None, finish: Some(Finish::Length) });
            return Ok(());
        }
        let r = &mut self.reqs[i];
        r.seq = engine.new_seq_small()?;
        let text = std::mem::take(&mut r.gen);
        r.prompt.extend(text);
        (r.fed, r.next, r.save_at, r.follow, r.turn_at) = (0, None, None, None, None);
        r.refeed.clear();
        r.draft.clear();
        // always fewer than now: the count includes this user
        r.parked = Some(running - 1);
        Ok(())
    }

    fn step_run(&mut self, engine: &mut Engine) -> Result<Vec<Event>> {
        let max_tokens = engine.max_tokens();
        self.steps += 1;
        if self.steps % LOAN_STEPS == 0 {
            engine.moe_loans_low()?;
        }
        if mix_env() {
            if let Some(ev) = self.mixed_step(engine, max_tokens)? {
                return Ok(ev);
            }
        }
        let mut ev = Vec::new();
        // 1. prompts, oldest first, within the token budget
        // one reader alone: as many tokens as the engine takes layer by layer
        let mut budget = if self.reqs.len() == 1 { self.prefill_budget.max(engine.layer_group()) } else { self.prefill_budget };
        let leaders: Vec<u64> = self.reqs.iter().filter(|r| r.fed < r.prompt.len() && r.parked.is_none()).map(|r| r.id).collect();
        let mut progressed = false;
        let first_k = if self.reqs.len() == 1 { self.spec_k } else { 1 };
        // P1: two or more prompts to read this step: one packed pass (no MTP drafts: their head reads prompts on the
        // one-at-a-time path)
        if pack_env() && !(self.spec_k > 0 && engine.has_mtp()) && engine.can_prefill_batch() {
            if self.packed_prompts(engine, &mut ev, &leaders)?.is_some() {
                budget = 0;                 // one prompt pass per step (the rest waits for the next step)
                progressed = true;
            }
        }
        for i in self.read_order() {
            if budget == 0 {
                break;
            }
            let r = &mut self.reqs[i];
            if r.fed >= r.prompt.len() || r.parked.is_some() {
                continue;
            }
            if let Some((lead, at)) = r.follow {
                if let Some(k) = self.kept.iter_mut().find(|k| k.tokens.len() == at && r.prompt.starts_with(&k.tokens)) {
                    // the leader's state is here: copy it and read only the rest
                    self.tick += 1;
                    k.tick = self.tick;
                    k.hits += 1;
                    engine.copy_seq(&k.seq, &mut r.seq)?;
                    r.fed = at;
                    r.cached = at;
                    self.cached_total += at as u64;
                    r.follow = None;
                    r.save_at = None;
                } else if leaders.contains(&lead) {
                    continue;               // still reading: wait for it
                } else {
                    r.follow = None;        // the leader is gone (cancelled, or no VRAM to keep): read it here
                }
            }
            let n = r.chunk(budget);
            if !Self::ensure_cap(&mut self.kept, engine, &mut r.seq, r.fed + n + 1)? {
                continue;                   // no VRAM to grow its cache now: wait
            }
            let chunk = &r.prompt[r.fed..r.fed + n];
            let last = r.fed + n == r.prompt.len();
            let spec_on = self.spec_k > 0 && engine.has_mtp();
            engine.swap_seq(&mut r.seq)?;
            // A7: with MTP drafts the head reads the prompt too (its cache), and drafts after the first token
            engine.set_mtp_track(spec_on);
            engine.tokens_ahead(&r.prompt[r.fed + n..]);
            let res = if last { engine.prefill(chunk).map(Some) } else { engine.feed(chunk).map(|_| None) };
            let res = match res {
                Ok(Some(mut lg)) => {
                    let sampled = r.sampler.sample(&mut lg);
                    let f = r.forced.pop_front();
                    let tok = f.unwrap_or(sampled);
                    r.sampler.commit(tok, f.is_some());
                    let d = if spec_on { engine.mtp_draft(tok, first_k) } else { Ok(Vec::new()) };
                    d.map(|d| Some((tok, d)))
                }
                Ok(None) => Ok(None),
                Err(e) => Err(e),
            };
            engine.set_mtp_track(false);
            engine.swap_seq(&mut r.seq)?;
            let first = res?;
            r.fed += n;
            budget -= n;
            progressed = true;
            Self::keep(&mut self.kept, &mut self.tick, self.prefix_cap, engine, r)?;
            if let Some((tok, d)) = first {
                r.produced += 1;
                r.next = Some(tok);
                r.draft = d;
                ev.push(Event { id: r.id, token: Some(tok), finish: None });
            }
        }
        // 2. one batched decode step for every generating user (skipping the ones whose first token ends them)
        Self::mark_finished(&mut self.reqs, &mut ev, max_tokens);
        let want: Vec<usize> = (0..self.reqs.len())
            .filter(|&i| self.reqs[i].next.is_some() && Self::done(&self.reqs[i], max_tokens).is_none())
            .collect();
        let spec_on = self.spec_k > 0 && engine.has_mtp();
        let any_refeed = want.iter().any(|&i| !self.reqs[i].refeed.is_empty());
        if (spec_on && want.len() <= self.spec_max_users) || any_refeed {
            return self.spec_step(engine, want, progressed, ev);
        }
        let mut gen = Vec::with_capacity(want.len());
        for &i in &want {
            let r = &mut self.reqs[i];
            let need = r.seq.seq_len() + 1;
            if Self::ensure_cap(&mut self.kept, engine, &mut r.seq, need)? {
                gen.push(i);
            }
        }
        let stuck = self.reqs.iter().any(|r| r.parked.is_none() && r.follow.is_none() && (r.fed < r.prompt.len() || r.next.is_some()));
        if gen.is_empty() && !progressed && stuck {
            self.give_way(engine, &mut ev)?;
            return Ok(ev);
        }
        for group in gen.chunks(self.max_batch.min(engine.prefill_chunk()).max(1)) {
            let mut sel: Vec<&mut Req> =
                self.reqs.iter_mut().enumerate().filter(|(i, _)| group.contains(i)).map(|(_, r)| r).collect();
            let tokens: Vec<u32> = sel.iter().map(|r| r.next.expect("generating")).collect();
            let (mut seqs, mut samp): (Vec<&mut SeqState>, Vec<&mut BatchSampler>) =
                sel.iter_mut().map(|r| (&mut r.seq, &mut r.sampler)).unzip();
            let out = engine.decode_batch_sample(&mut seqs, &tokens, &mut samp)?;
            for (r, sampled) in sel.iter_mut().zip(out) {
                let f = r.forced.pop_front();
                let tok = f.unwrap_or(sampled);
                r.sampler.commit(tok, f.is_some());
                r.draft.clear();     // A7: a draft is for one position only
                r.next = Some(tok);
                r.produced += 1;
                ev.push(Event { id: r.id, token: Some(tok), finish: None });
            }
        }
        Self::mark_finished(&mut self.reqs, &mut ev, max_tokens);
        Ok(ev)
    }

    /// P1 (2026-12-13): the prompt part of a step as one packed pass when two or more prompts can be read: followers
    /// whose leader's state is kept copy it first, then every waiting prompt (oldest first, within the step's token
    /// budget, up to its shared-prefix stop) gets its chunk in one [`Engine::prefill_batch`]. Returns the tokens read,
    /// or None when fewer than two prompts could go (the one-at-a-time loop of [`Scheduler::step`] reads them).
    fn packed_prompts(&mut self, engine: &mut Engine, ev: &mut Vec<Event>, leaders: &[u64]) -> Result<Option<usize>> {
        // followers whose leader has kept its state: copy it (the one-at-a-time loop does the same)
        for r in self.reqs.iter_mut() {
            if r.fed >= r.prompt.len() || r.parked.is_some() {
                continue;
            }
            if let Some((lead, at)) = r.follow {
                if let Some(k) = self.kept.iter_mut().find(|k| k.tokens.len() == at && r.prompt.starts_with(&k.tokens)) {
                    self.tick += 1;
                    k.tick = self.tick;
                    k.hits += 1;
                    engine.copy_seq(&k.seq, &mut r.seq)?;
                    r.fed = at;
                    r.cached = at;
                    self.cached_total += at as u64;
                    r.follow = None;
                    r.save_at = None;
                } else if !leaders.contains(&lead) {
                    r.follow = None;        // the leader is gone: read it here
                }
            }
        }
        let rows_max = self.prefill_budget.min(engine.prefill_chunk());
        let mut budget = rows_max;
        let mut picks: Vec<(usize, usize)> = Vec::new();   // (request index, tokens this step)
        for i in self.read_order() {
            if budget == 0 || picks.len() + 1 > MAX_BATCH {
                break;
            }
            let r = &self.reqs[i];
            if r.fed >= r.prompt.len() || r.follow.is_some() || r.parked.is_some() {
                continue;
            }
            let n = r.chunk(budget);
            if n == 0 {
                continue;
            }
            let need = r.fed + n + 1;
            if !Self::ensure_cap(&mut self.kept, engine, &mut self.reqs[i].seq, need)? {
                continue;                   // no VRAM to grow its cache now: wait
            }
            picks.push((i, n));
            budget -= n;
        }
        if picks.len() < 2 {
            return Ok(None);
        }
        let mut prs: Vec<(&mut Req, usize)> = Vec::with_capacity(picks.len());
        for (i, r) in self.reqs.iter_mut().enumerate() {
            if let Some(&(_, n)) = picks.iter().find(|p| p.0 == i) {
                prs.push((r, n));
            }
        }
        let chunks: Vec<Vec<u32>> = prs.iter().map(|(r, n)| r.prompt[r.fed..r.fed + n].to_vec()).collect();
        let lasts: Vec<bool> = prs.iter().map(|(r, n)| r.fed + n == r.prompt.len()).collect();
        let lgs = {
            let mut prompts: Vec<(&mut SeqState, &[u32], bool)> = prs.iter_mut().zip(&chunks).zip(&lasts)
                .map(|(((r, _), c), &l)| (&mut r.seq, c.as_slice(), l))
                .collect();
            engine.prefill_batch(&mut prompts)?
        };
        let mut read = 0;
        for ((pr, n), lg) in prs.iter_mut().zip(lgs) {
            pr.fed += *n;
            read += *n;
            Self::keep(&mut self.kept, &mut self.tick, self.prefix_cap, engine, pr)?;
            if let Some(mut lg) = lg {
                let sampled = pr.sampler.sample(&mut lg);
                let f = pr.forced.pop_front();
                let tok = f.unwrap_or(sampled);
                pr.sampler.commit(tok, f.is_some());
                pr.produced += 1;
                pr.next = Some(tok);
                pr.draft.clear();
                ev.push(Event { id: pr.id, token: Some(tok), finish: None });
            }
        }
        Ok(Some(read))
    }

    /// M1.4 (2026-12-12): while users generate and a prompt waits, one step decodes every generating user and reads
    /// the next chunk of the oldest waiting prompt together ([`Engine::decode_batch_mixed`]): the prompt shares the
    /// generating users' weight reads instead of stopping them for a pass of its own. `None`: the plain path takes
    /// this step (nobody generating, no prompt, drafts on, a prompt following a shared prefix, too many users, or no
    /// VRAM to grow a cache).
    fn mixed_step(&mut self, engine: &mut Engine, max_tokens: usize) -> Result<Option<Vec<Event>>> {
        let want: Vec<usize> = (0..self.reqs.len())
            .filter(|&i| {
                let r = &self.reqs[i];
                r.next.is_some() && r.refeed.is_empty() && Self::done(r, max_tokens).is_none()
            })
            .collect();
        let b = want.len();
        let spec_on = self.spec_k > 0 && engine.has_mtp();
        if !engine.can_prefill_batch() || b == 0 || b + 1 > MAX_BATCH || b > self.max_batch || (spec_on && b <= self.spec_max_users)
            || self.reqs.iter().any(|r| !r.refeed.is_empty()) {
            return Ok(None);
        }
        // waiting prompts, oldest first, within the token budget (prompts following a shared prefix: plain path)
        let mut budget = self.prefill_budget.min(mix_budget()).min(engine.prefill_chunk().saturating_sub(b));
        let mut picks: Vec<(usize, usize)> = Vec::new();   // (request index, tokens this step)
        for i in self.read_order() {
            if budget == 0 || b + picks.len() + 1 > MAX_BATCH {
                break;
            }
            let r = &self.reqs[i];
            if r.fed >= r.prompt.len() || r.follow.is_some() || r.parked.is_some() || want.contains(&i) {
                continue;
            }
            let n = r.chunk(budget);
            if n == 0 {
                continue;
            }
            let need = r.fed + n + 1;
            if !Self::ensure_cap(&mut self.kept, engine, &mut self.reqs[i].seq, need)? {
                continue;
            }
            picks.push((i, n));
            budget -= n;
        }
        if picks.is_empty() {
            return Ok(None);
        }
        for &i in &want {
            let need = self.reqs[i].seq.seq_len() + 1;
            if !Self::ensure_cap(&mut self.kept, engine, &mut self.reqs[i].seq, need)? {
                return Ok(None);
            }
        }
        let mut ev = Vec::new();
        let mut sel: Vec<&mut Req> = Vec::with_capacity(b);
        let mut prs: Vec<(&mut Req, usize)> = Vec::with_capacity(picks.len());
        for (i, r) in self.reqs.iter_mut().enumerate() {
            if let Some(&(_, n)) = picks.iter().find(|p| p.0 == i) {
                prs.push((r, n));
            } else if want.contains(&i) {
                sel.push(r);
            }
        }
        let tokens: Vec<u32> = sel.iter().map(|r| r.next.expect("generating")).collect();
        let chunks: Vec<Vec<u32>> = prs.iter().map(|(r, n)| r.prompt[r.fed..r.fed + n].to_vec()).collect();
        let lasts: Vec<bool> = prs.iter().map(|(r, n)| r.fed + n == r.prompt.len()).collect();
        let (out, lgs) = {
            let (mut seqs, mut samp): (Vec<&mut SeqState>, Vec<&mut BatchSampler>) =
                sel.iter_mut().map(|r| (&mut r.seq, &mut r.sampler)).unzip();
            let mut prompts: Vec<(&mut SeqState, &[u32], bool)> = prs.iter_mut().zip(&chunks).zip(&lasts)
                .map(|(((r, _), c), &l)| (&mut r.seq, c.as_slice(), l))
                .collect();
            engine.decode_batch_mixed(&mut seqs, &tokens, &mut samp, &mut prompts)?
        };
        for (r, sampled) in sel.iter_mut().zip(out) {
            let f = r.forced.pop_front();
            let tok = f.unwrap_or(sampled);
            r.sampler.commit(tok, f.is_some());
            r.draft.clear();
            r.next = Some(tok);
            r.produced += 1;
            ev.push(Event { id: r.id, token: Some(tok), finish: None });
        }
        for ((pr, n), lg) in prs.iter_mut().zip(lgs) {
            pr.fed += *n;
            Self::keep(&mut self.kept, &mut self.tick, self.prefix_cap, engine, pr)?;
            if let Some(mut lg) = lg {
                let sampled = pr.sampler.sample(&mut lg);
                let f = pr.forced.pop_front();
                let tok = f.unwrap_or(sampled);
                pr.sampler.commit(tok, f.is_some());
                pr.produced += 1;
                pr.next = Some(tok);
                pr.draft.clear();
                ev.push(Event { id: pr.id, token: Some(tok), finish: None });
            }
        }
        Self::mark_finished(&mut self.reqs, &mut ev, max_tokens);
        Ok(Some(ev))
    }

    /// A7: the decode part of a step with speculative decoding: every generating user's input is the tokens it must
    /// read again (after a rejected draft), its last token and (while few users generate) its MTP draft; one batched
    /// verify step per group of up to MAX_BATCH rows; each user keeps its accepted draft and the next token, or is set
    /// back and reads the kept tokens again next step. The MTP head makes the next drafts from the same step's rows.
    fn spec_step(&mut self, engine: &mut Engine, want: Vec<usize>, progressed: bool, mut ev: Vec<Event>) -> Result<Vec<Event>> {
        let max_tokens = engine.max_tokens();
        let drafting = self.spec_k > 0 && engine.has_mtp() && want.len() <= self.spec_max_users;
        let kv8 = engine.kv8_groups();
        let n_draft = if want.len() == 1 { self.spec_k } else { self.spec_k.min(1) };
        let rows_max = MAX_BATCH.min(engine.prefill_chunk());
        let mut plan: Vec<(usize, Vec<u32>)> = Vec::with_capacity(want.len());
        for &i in &want {
            let r = &mut self.reqs[i];
            let p0 = r.seq.seq_len();
            let mut inp = r.refeed.clone();
            inp.push(r.next.expect("generating"));
            let base = inp.len();
            for &d in r.draft.iter().take(if drafting && r.forced.is_empty() && !r.sampler.constrained() { n_draft } else { 0 }) {
                let last = p0 + inp.len();       // the draft's position
                let close = p0 / 128 * 128 + 127;
                let room = r.produced + 1 + (inp.len() - base) < r.params.max_new && last + 2 < max_tokens;
                if !room || (kv8 && last >= close) || inp.len() >= 8 {
                    break;
                }
                inp.push(d);
            }
            if Self::ensure_cap(&mut self.kept, engine, &mut r.seq, p0 + inp.len())? {
                plan.push((i, inp));
            }
        }
        if plan.is_empty() && !progressed {
            let stuck = self.reqs.iter().any(|r| r.parked.is_none() && r.follow.is_none() && (r.fed < r.prompt.len() || r.next.is_some()));
            if stuck {
                self.give_way(engine, &mut ev)?;
                return Ok(ev);
            }
        }
        // groups of at most rows_max rows
        let mut groups: Vec<Vec<(usize, Vec<u32>)>> = Vec::new();
        let mut rows = 0;
        for p in plan {
            if groups.is_empty() || rows + p.1.len() > rows_max || groups.last().expect("one").len() >= self.max_batch {
                groups.push(Vec::new());
                rows = 0;
            }
            rows += p.1.len();
            groups.last_mut().expect("pushed").push(p);
        }
        if std::env::var("ATSE_MTP_DEBUG").is_ok() {
            eprintln!("spec_step: {} users, drafting {drafting}, rows {:?}", want.len(),
                      groups.iter().map(|g| g.iter().map(|x| x.1.len()).collect::<Vec<_>>()).collect::<Vec<_>>());
        }
        for group in groups {
            let idx: Vec<usize> = group.iter().map(|g| g.0).collect();
            let inputs: Vec<Vec<u32>> = group.into_iter().map(|g| g.1).collect();
            let mut sel: Vec<&mut Req> =
                self.reqs.iter_mut().enumerate().filter(|(i, _)| idx.contains(i)).map(|(_, r)| r).collect();
            let am = {
                let mut seqs: Vec<&mut SeqState> = sel.iter_mut().map(|r| &mut r.seq).collect();
                engine.spec_batch(&mut seqs, &inputs)?
            };
            let total: usize = inputs.iter().map(Vec::len).sum();
            let (mut keep, mut news, mut nexts, mut from) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
            let mut row0 = 0;
            for (r, inp) in sel.iter_mut().zip(&inputs) {
                let rf = r.refeed.len();
                let (k, mut new) = engine.spec_accept(&am, row0, total, inp, rf, &mut r.sampler)?;
                let mut forced = false;
                if new.len() == 1 {
                    if let Some(f) = r.forced.pop_front() {
                        new[0] = f;
                        forced = true;
                    }
                }
                new.iter().for_each(|&t| r.sampler.commit(t, forced));
                let drafted = inp.len() - rf - 1;
                self.spec_drafted += drafted as u64;
                self.spec_accepted += (new.len() - 1) as u64;
                nexts.push(*new.last().expect("one token"));
                keep.push(k);
                from.push(rf);
                news.push(new);
                row0 += inp.len();
            }
            let drafts = {
                let mut seqs: Vec<&mut SeqState> = sel.iter_mut().map(|r| &mut r.seq).collect();
                engine.spec_batch_settle(&mut seqs, &inputs, &keep, &nexts, &from, n_draft)?
            };
            for (((r, inp), (k, new)), d) in sel.iter_mut().zip(&inputs).zip(keep.iter().zip(news)).zip(drafts) {
                r.refeed = if *k < inp.len() && !engine.batch_snap_used() { inp[..*k].to_vec() } else { Vec::new() };
                r.draft = d;
                for tok in new {
                    r.next = Some(tok);
                    r.produced += 1;
                    ev.push(Event { id: r.id, token: Some(tok), finish: None });
                    if Self::done(r, max_tokens).is_some() {
                        break;
                    }
                }
            }
        }
        Self::mark_finished(&mut self.reqs, &mut ev, max_tokens);
        Ok(ev)
    }

    /// Why `r` is finished, if it is: its last token is a stop token, it produced max_new, or the context is full.
    fn done(r: &Req, max_tokens: usize) -> Option<Finish> {
        let tok = r.next?;
        if r.params.stop.contains(&tok) {
            return Some(Finish::Stop);
        }
        if r.produced >= r.params.max_new || r.seq.seq_len() + r.refeed.len() + 1 >= max_tokens {
            return Some(Finish::Length);
        }
        None
    }

    /// Remove finished requests, adding their finish event.
    fn mark_finished(reqs: &mut VecDeque<Req>, ev: &mut Vec<Event>, max_tokens: usize) {
        reqs.retain(|r| match Self::done(r, max_tokens) {
            Some(f) => {
                ev.push(Event { id: r.id, token: None, finish: Some(f) });
                false
            }
            None => true,
        });
    }
}
