//! `thinking_token_budget` of a request: at most so many tokens of thinking, then `</think>`, then the answer.
//!
//! It uses the grammar hooks of the engine. The engine checks no token before the budget is used up, unless there is a schema, too.
//! The row behind it allows only `</think>`, and then the hooks go. If the budget ends inside a character, the tokens that finish
//! this character and bring nothing else come first.

use crate::json_schema::{AdvanceStatus, GrammarSession, SchemaMask, SchemaSession};
use crate::{encoding1214, ffi, tokenizer1214::BpeTokenizer1214, JsonVal};
use std::collections::HashMap;
use std::sync::Arc;

pub const FIELD: &str = "thinking_token_budget";

#[derive(Clone)]
pub struct Budget {
    tokens: u32,
    /// `</think>` in the loaded tokenizer. None if it is not the token that the model knows as that.
    think_end: Option<i32>,
    char_parts: Arc<HashMap<i32, Vec<u8>>>,
}

impl Budget {
    pub fn from_request(root: &JsonVal, tokenizer: &BpeTokenizer1214) -> Result<Option<Self>, String> {
        let tokens = match root.get(FIELD) {
            None | Some(JsonVal::Null) => return Ok(None),
            Some(JsonVal::Num(n)) => n.parse::<u32>().ok(),
            Some(_) => None,
        };
        let tokens = tokens.ok_or("Expected an integer >= 0")?;
        let think_end = tokenizer.special_token_id(encoding1214::THINK_END).filter(|&id| id == crate::THINK_TOKEN_IDS.1);
        Ok(Some(Self { tokens, think_end, char_parts: tokenizer.char_parts() }))
    }

    #[cfg(test)]
    pub fn can_end_thinking(tokenizer: &BpeTokenizer1214) -> bool {
        let root = crate::parse_json(r#"{"thinking_token_budget":1}"#).unwrap();
        Self::from_request(&root, tokenizer).unwrap().unwrap().think_end.is_some()
    }

    /// Whether the budget ended the thinking. `thinking`: the tokens of thinking that have arrived, with `</think>` if it is
    /// among them (`closed`).
    pub fn ended(this: &Option<Self>, thinking: usize, closed: bool) -> bool {
        closed && this.as_ref().is_some_and(|b| thinking > b.tokens as usize)
    }

    /// A member for the answer, with a comma before it. Nothing if the request did not ask for a budget.
    pub fn json(this: &Option<Self>, thinking: usize, closed: bool) -> String {
        this.as_ref().map_or(String::new(), |_| format!(",\"thinking_budget_reached\":{}", Self::ended(this, thinking, closed)))
    }
}

/// What the tokens of a request must keep to: a JSON schema, a budget for the thinking, or both.
#[derive(Clone)]
pub struct Constraint {
    schema: Option<Arc<SchemaMask>>,
    budget: Option<Budget>,
}

impl Constraint {
    /// None if there is nothing to keep to. A budget is that without thinking, or if `max_tokens` ends the request before it does.
    pub fn new(
        schema: Option<Arc<SchemaMask>>,
        budget: &Option<Budget>,
        params: &ffi::Ds41ReqParams,
        engine_can: bool,
    ) -> Result<Option<Self>, &'static str> {
        let budget = budget.clone().filter(|b| params.thinking_mode != 0 && b.ends_before(params.max_tokens));
        match &budget {
            Some(_) if !engine_can => return Err("This engine is too old to end the thinking of a request"),
            Some(b) if b.think_end.is_none() => {
                return Err("The thinking of a request cannot be ended: </think> is missing in the tokenizer or has another number than in the model");
            }
            _ => {}
        }
        Ok((schema.is_some() || budget.is_some()).then_some(Self { schema, budget }))
    }

    pub fn has_schema(&self) -> bool {
        self.schema.is_some()
    }

    /// With the tokens that nobody has to check.
    pub fn hooks(&self, max_tokens: i32) -> Option<(ffi::OwnedGrammarHooks, Option<ffi::FreeTokens>)> {
        let schema = self.schema.as_ref().map(|mask| SchemaSession::new(Arc::clone(mask)));
        let budget = self.budget.as_ref().filter(|b| b.ends_before(max_tokens));
        match budget.and_then(|b| b.think_end.map(|end| Thinking::new(b, end, max_tokens))) {
            Some(thinking) => {
                let first_checked = budget.map_or(0, |b| b.tokens);
                let free = schema.is_none().then_some(ffi::FreeTokens { first_checked, last: thinking.think_end });
                Some((BudgetSession { thinking, schema }.into_c_hooks(), free))
            }
            None => schema.map(|s| (s.into_c_hooks(), None)),
        }
    }
}

impl Budget {
    fn ends_before(&self, max_tokens: i32) -> bool {
        i64::from(self.tokens) < i64::from(max_tokens)
    }
}

/// How far the thinking has come.
#[derive(Clone)]
struct Thinking {
    think_end: i32,
    char_parts: Arc<HashMap<i32, Vec<u8>>>,
    /// Tokens that may still come. None after `</think>`.
    left: Option<usize>,
    /// Tokens until `max_tokens` ends the request.
    room: usize,
    /// The bytes of a character that is not complete yet.
    open_char: Vec<u8>,
}

impl Thinking {
    fn new(budget: &Budget, think_end: i32, max_tokens: i32) -> Self {
        let char_parts = Arc::clone(&budget.char_parts);
        Self { think_end, char_parts, left: Some(budget.tokens as usize), room: max_tokens.max(0) as usize, open_char: Vec::new() }
    }

    /// The budget is used up: from here on only what `allowed` says.
    fn at_the_end(&self) -> bool {
        self.left == Some(0)
    }

    /// The tokens that may come at the end: those that go on with the open character and bring nothing else, or else `</think>`.
    /// A character has at most four bytes, so `</think>` comes after at most three such tokens. Those that `max_tokens` would cut
    /// off before the end of the character are not begun; there is a token for every single byte.
    fn allowed(&self) -> Vec<i32> {
        let length = match self.open_char.first() {
            Some(0xF0..) => 4,
            Some(0xE0..) => 3,
            _ => 2,
        };
        let goes_on = |bytes: &[u8]| match std::str::from_utf8(&[&self.open_char, bytes].concat()) {
            Ok(text) => text.chars().count() == 1,
            Err(e) => {
                let missing = length - (self.open_char.len() + bytes.len()).min(length);
                e.valid_up_to() == 0 && e.error_len().is_none() && missing < self.room
            }
        };
        let mut tokens = Vec::new();
        if !self.open_char.is_empty() {
            tokens.extend(self.char_parts.iter().filter(|(_, bytes)| goes_on(bytes)).map(|(&token, _)| token));
        }
        if tokens.is_empty() {
            tokens.push(self.think_end);
        }
        tokens
    }

    fn push(&mut self, token: i32) {
        let Some(left) = &mut self.left else { return };
        if token == self.think_end {
            self.left = None;
            return;
        }
        *left = left.saturating_sub(1);
        self.room = self.room.saturating_sub(1);
        if token == crate::EOS_TOKEN_ID {
            return; // ignored, and not in the text: an open character goes on behind it
        }
        let Some(bytes) = self.char_parts.get(&token) else { return self.open_char.clear() };
        self.open_char.extend_from_slice(bytes);
        while let Err(e) = std::str::from_utf8(&self.open_char) {
            self.open_char.drain(..e.valid_up_to() + e.error_len().unwrap_or(0));
            if e.error_len().is_none() {
                return;
            }
        }
        self.open_char.clear();
    }
}

struct BudgetSession {
    thinking: Thinking,
    schema: Option<SchemaSession>,
}

impl GrammarSession for BudgetSession {
    fn build_verify_masks_into(&self, drafts: &[i32], words: usize, masks: &mut [u32], active: &mut [u8]) -> Result<(), ()> {
        let rows = drafts.len() + 1;
        let end = self.thinking.think_end as usize;
        if active.len() < rows || masks.len() < rows.saturating_mul(words) || end / 32 >= words {
            return Err(());
        }
        match &self.schema {
            Some(schema) => schema.build_verify_masks_into(drafts, words, masks, active)?,
            None => active[..rows].fill(0),
        }
        // The rows behind the budget, if the drafts get there without a `</think>` of their own.
        let mut thinking = self.thinking.clone();
        for row in 0..rows {
            let draft = drafts.get(row);
            if thinking.at_the_end() {
                let mask = &mut masks[row * words..(row + 1) * words];
                mask.fill(0);
                let allowed = thinking.allowed();
                for &token in &allowed {
                    if let Some(word) = mask.get_mut(token as usize / 32) {
                        *word |= 1 << (token % 32);
                    }
                }
                active[row] = 1;
                if !draft.is_some_and(|d| allowed.contains(d)) {
                    break;
                }
            }
            if let Some(&draft) = draft {
                thinking.push(draft);
            }
        }
        Ok(())
    }

    fn advance_committed(&mut self, tokens: &[i32]) -> AdvanceStatus {
        for token in tokens {
            if self.thinking.at_the_end() && !self.thinking.allowed().contains(token) {
                return AdvanceStatus::DeadEnd;
            }
            self.thinking.push(*token);
            if let Some(schema) = &mut self.schema {
                let status = schema.advance_committed(std::slice::from_ref(token));
                if status != AdvanceStatus::Continue {
                    return status;
                }
            }
        }
        AdvanceStatus::Continue
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const END: i32 = 40;

    /// The tokens 50 to 52 are the bytes of one character. 53 is the last one of them and the first one of the next character, 54
    /// the last one and an `A`.
    fn budget(tokens: u32) -> Budget {
        let parts = [(50, vec![0xE2]), (51, vec![0x82]), (52, vec![0xAC]), (53, vec![0xAC, 0xE2]), (54, vec![0xAC, b'A'])];
        Budget { tokens, think_end: Some(END), char_parts: Arc::new(parts.into()) }
    }

    fn session(tokens: u32) -> BudgetSession {
        BudgetSession { thinking: Thinking::new(&budget(tokens), END, i32::MAX), schema: None }
    }

    impl BudgetSession {
        fn clone_with(&self, tokens: &[i32]) -> AdvanceStatus {
            BudgetSession { thinking: self.thinking.clone(), schema: None }.advance_committed(tokens)
        }
    }

    /// For each row: None = everything is allowed.
    fn rows(s: &BudgetSession, drafts: &[i32]) -> Vec<Option<Vec<i32>>> {
        let n = drafts.len() + 1;
        let (mut masks, mut active) = (vec![u32::MAX; n * 3], vec![7u8; n]);
        s.build_verify_masks_into(drafts, 3, &mut masks, &mut active).unwrap();
        let tokens = |row: &[u32]| (0..96).filter(|t| row[t / 32] >> (t % 32) & 1 == 1).map(|t| t as i32).collect();
        (0..n).map(|r| (active[r] == 1).then(|| tokens(&masks[r * 3..][..3]))).collect()
    }

    #[test]
    fn only_the_row_behind_the_budget_is_masked() {
        let only_end = || Some(vec![END]);
        let mut s = session(3);
        assert_eq!(rows(&s, &[]), [None]);
        assert_eq!(rows(&s, &[1, 2]), [None, None, None]);
        assert_eq!(rows(&s, &[1, 2, 3, 4, 5]), [None, None, None, only_end(), None, None]);
        assert_eq!(rows(&s, &[1, 2, 3, END, 5]), [None, None, None, only_end(), None, None]);
        assert_eq!(rows(&s, &[1, END, 3, 4, 5]), vec![None; 6], "the thinking ends before");
        assert_eq!(s.advance_committed(&[1, 2]), AdvanceStatus::Continue);
        assert_eq!(rows(&s, &[3, 4]), [None, only_end(), None]);
        assert_eq!(s.advance_committed(&[3]), AdvanceStatus::Continue);
        assert_eq!(rows(&s, &[4]), [only_end(), None]);
        assert_eq!(s.advance_committed(&[END, 1, 2, 3, 4]), AdvanceStatus::Continue);
        assert_eq!(rows(&s, &[1, 2, 3, 4]), vec![None; 5], "the answer is free");
    }

    #[test]
    fn a_budget_of_zero_an_early_end_and_a_wrong_token() {
        let mut s = session(0);
        assert_eq!(rows(&s, &[1]), [Some(vec![END]), None]);
        assert_eq!(s.advance_committed(&[1]), AdvanceStatus::DeadEnd);
        let mut s = session(2);
        assert_eq!(s.advance_committed(&[1]), AdvanceStatus::Continue);
        assert_eq!(s.advance_committed(&[END]), AdvanceStatus::Continue);
        assert_eq!(rows(&s, &[1, 2]), vec![None; 3]);
        // A vocabulary without the token cannot be masked.
        assert!(s.build_verify_masks_into(&[], 1, &mut [0], &mut [0]).is_err());
    }

    #[test]
    fn a_character_is_finished_first() {
        let only_end = || Some(vec![END]);
        let go_on = || Some(vec![51, 52]); // neither 53 nor 54, which bring more, nor END
        let mut s = session(2);
        assert_eq!(rows(&s, &[1, 50, 51, 52, 1]), [None, None, go_on(), go_on(), only_end(), None]);
        assert_eq!(rows(&s, &[50, 51, 52, 1]), [None, None, go_on(), only_end(), None]);
        assert_eq!(rows(&s, &[1, 50, 1, 1]), [None, None, go_on(), None, None], "the draft is refused");
        assert_eq!(rows(&s, &[1, 50, 51, 53, 51]), [None, None, go_on(), go_on(), None, None]);
        assert_eq!(rows(&s, &[1, 50, END, 1]), [None, None, go_on(), None, None], "not before the character is finished");
        assert_eq!(rows(&s, &[51, 52, 1]), [None, None, only_end(), None], "bytes without a beginning do not wait");
        assert_eq!(rows(&s, &[50, crate::EOS_TOKEN_ID, 51, 52, 1]), [None, None, go_on(), go_on(), only_end(), None], "an ignored end is not in the text");
        assert_eq!(s.advance_committed(&[1, 50, 51]), AdvanceStatus::Continue);
        assert_eq!(rows(&s, &[52]), [go_on(), only_end()]);
        assert_eq!(s.clone_with(&[53]), AdvanceStatus::DeadEnd);
        assert_eq!(s.advance_committed(&[52]), AdvanceStatus::Continue);
        assert_eq!(s.advance_committed(&[1]), AdvanceStatus::DeadEnd);
        // E2 82 AC E2 | 82: the budget ends inside the second one, begun by the token that finished the first one.
        assert_eq!(rows(&session(3), &[50, 51, 53, 51, 52, 1]), [None, None, None, go_on(), go_on(), only_end(), None]);
    }

    /// `max_tokens` ends the request in the middle of the character, or with it.
    #[test]
    fn a_character_that_max_tokens_would_cut_is_not_gone_on_with() {
        for (max_tokens, begun, want) in [
            (2, &[50][..], vec![END]), // one token is left and two bytes are missing: no half a character more, but the end
            (3, &[50], vec![51, 52]),
            (3, &[50, 51], vec![51, 52]),
        ] {
            let mut s = BudgetSession { thinking: Thinking::new(&budget(1), END, max_tokens), schema: None };
            assert_eq!(rows(&s, begun)[begun.len()], Some(want.clone()), "{max_tokens} {begun:?}, with drafts");
            assert_eq!(s.advance_committed(begun), AdvanceStatus::Continue);
            assert_eq!(rows(&s, &[]), [Some(want)], "{max_tokens} {begun:?}");
        }
    }

    #[test]
    fn a_character_that_no_token_finishes_does_not_wait() {
        let parts = |parts: &[(i32, &[u8])]| Arc::new(parts.iter().map(|(t, b)| (*t, b.to_vec())).collect::<HashMap<_, _>>());
        let more: [(i32, &[u8]); 4] = [(50, &[0xE2, 0x82]), (53, &[0xAC, 0xE2]), (54, &[0xAC, b'A']), (55, &[0xAC])];
        for (known, want) in [(&more[..], 55), (&more[..3], END)] {
            let b = Budget { char_parts: parts(known), ..budget(1) };
            let mut s = BudgetSession { thinking: Thinking::new(&b, END, 100), schema: None };
            assert_eq!(rows(&s, &[50]), [None, Some(vec![want])]);
            assert_eq!(s.advance_committed(&[50]), AdvanceStatus::Continue);
            assert_eq!(s.clone_with(&[54]), AdvanceStatus::DeadEnd);
            assert_eq!(s.clone_with(&[if want == END { 55 } else { END }]), AdvanceStatus::DeadEnd);
            assert_eq!(s.clone_with(&[want]), AdvanceStatus::Continue);
        }
    }

    #[test]
    fn the_answer_says_what_has_arrived() {
        let b = Some(budget(8));
        for (thinking, closed, reached) in [(0, false, false), (8, true, false), (9, true, true), (11, true, true), (9, false, false)] {
            assert_eq!(Budget::json(&b, thinking, closed), format!(",\"thinking_budget_reached\":{reached}"));
        }
        assert_eq!(Budget::json(&None, 9, true), "");
    }

    #[test]
    fn without_effect_there_are_no_hooks() {
        let b = Some(budget(8));
        let new = |b: &Option<Budget>, thinking_mode, max_tokens, engine_can| {
            let params = ffi::Ds41ReqParams { thinking_mode, max_tokens, ..crate::tests::short_req(1, 1) };
            Constraint::new(None, b, &params, engine_can).map(|c| c.is_some())
        };
        for engine_can in [false, true] {
            assert_eq!(new(&None, 1, 100, engine_can), Ok(false));
            assert_eq!(new(&b, 0, 100, engine_can), Ok(false));
            assert_eq!(new(&b, 1, 8, engine_can), Ok(false));
        }
        assert_eq!(new(&b, 1, 9, true), Ok(true));
        assert!(new(&b, 1, 9, false).is_err());
        assert!(new(&Some(Budget { think_end: None, ..budget(8) }), 1, 9, true).is_err());
        let c = Constraint { schema: None, budget: b };
        assert!(c.hooks(8).is_none());
        assert_eq!(c.hooks(9).unwrap().1, Some(ffi::FreeTokens { first_checked: 8, last: END }));
    }
}
