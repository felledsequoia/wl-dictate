//! Prompt text and LLM output cleaning (`wldictate/transform.py`, part 1).
//!
//! The Python regexes are matched by hand with `re` semantics: `\s` is
//! [`is_space`], `IGNORECASE` is [`ignorecase_eq`], lengths are in
//! characters.

use crate::pycompat::{ignorecase_eq, is_space, strip};

pub const SYSTEM_PROMPT: &str = include_str!("system_prompt.txt");

/// Output prefix marking a revision of the previous output (see
/// [`SYSTEM_PROMPT`]).
pub const REVISE_MARKER: &str = "@@REVISE@@";

const THINK_OPEN: &str = "<think>";
const THINK_CLOSE: &str = "</think>";
const FENCE: &str = "```";
const TRUNCATED: &str = "…[truncated]";

/// The fields of a `ScreenContext` the prompt shows.
#[derive(Debug, Clone, Default)]
pub struct Context<'a> {
    pub window_class: &'a str,
    pub window_title: &'a str,
    pub selection: &'a str,
    pub clipboard: &'a str,
}

/// `text[:max_chars] + "…[truncated]"` when longer (Python slice rules,
/// so a negative cap counts from the end).
pub fn truncate(text: &str, max_chars: i64) -> String {
    let n = text.chars().count() as i64;
    if n <= max_chars {
        return text.to_owned();
    }
    let keep = if max_chars < 0 {
        (n + max_chars).max(0)
    } else {
        max_chars
    };
    let mut out: String = text.chars().take(keep as usize).collect();
    out.push_str(TRUNCATED);
    out
}

fn or<'a>(s: &'a str, placeholder: &'a str) -> &'a str {
    if s.is_empty() { placeholder } else { s }
}

/// Everything before the transcript; including the app hint, which
/// deliberately sits BEFORE `TRANSCRIPT:` so the whole prefix is
/// byte-identical between the prewarm request (empty transcript) and the
/// real one. Both prompt caches key on the longest common prefix (llama.cpp
/// KV reuse and Anthropic cache_control), so the split point must be after
/// everything stable and before the only thing that changes.
pub fn user_prefix(c: &Context, hint: &str) -> String {
    let mut out = format!(
        "FOCUSED WINDOW: class={} title={}\n\nPRIMARY SELECTION:\n{}\n\nCLIPBOARD:\n{}\n\n",
        or(c.window_class, "(unknown)"),
        or(c.window_title, "(unknown)"),
        or(c.selection, "(empty)"),
        or(c.clipboard, "(empty)"),
    );
    if !hint.is_empty() {
        out.push_str(&format!("APP GUIDANCE: {hint}\n\n"));
    }
    out.push_str("TRANSCRIPT:\n");
    out
}

pub fn build_user_message(c: &Context, transcript: &str) -> String {
    user_prefix(c, "") + transcript
}

/// `_RE_THINK.sub("", text)`: drop every closed `<think>…</think>` block.
fn drop_think_blocks(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(i) = rest.find(THINK_OPEN) {
        let Some(j) = rest[i + THINK_OPEN.len()..].find(THINK_CLOSE) else {
            break;
        };
        out.push_str(&rest[..i]);
        rest = &rest[i + THINK_OPEN.len() + j + THINK_CLOSE.len()..];
    }
    out.push_str(rest);
    out
}

/// Case-insensitive `kw` at the start of `chars`.
fn starts_ci(chars: &[char], kw: &str) -> bool {
    let mut i = 0;
    for p in kw.chars() {
        match chars.get(i) {
            Some(&c) if ignorecase_eq(c, p) => i += 1,
            _ => return false,
        }
    }
    true
}

/// A keyword starting at char offset ≤ `before` with ≤ `after` chars
/// between its end and the colon (`len` = chars before the colon).
fn keyword_within(head: &[char], kws: &[&str], before: usize, after: usize) -> bool {
    kws.iter().any(|kw| {
        let k = kw.chars().count();
        (0..=before.min(head.len())).any(|i| {
            i + k <= head.len() && head.len() - i - k <= after && starts_ci(&head[i..], kw)
        })
    })
}

/// A leading alternative: one of `kws` at the start, ≤ `after` chars more.
fn leads_with(head: &[char], kws: &[&str], after: usize) -> bool {
    kws.iter().any(|kw| {
        let k = kw.chars().count();
        head.len() >= k && head.len() - k <= after && starts_ci(head, kw)
    })
}

/// Announcement labels some models prefix despite instructions ("Here is
/// the translation:", "这是中文翻译：", "Output:"). Stripped once from the
/// start; keyword-gated so legitimate colon-bearing dictation survives.
/// `_RE_PREAMBLE.sub("", text, count=1)`.
pub fn strip_preamble(text: &str) -> &str {
    // No alternative can run past a colon or newline, so a match always ends
    // at the first one, and only if it is a colon.
    let Some((at, sep)) = text
        .char_indices()
        .find(|&(_, c)| matches!(c, ':' | '：' | '\n'))
    else {
        return text;
    };
    if sep == '\n' {
        return text;
    }
    let head: Vec<char> = text[..at].chars().collect();
    let matched = leads_with(&head, &["sure", "okay", "of course"], 40)
        || leads_with(&head, &["here's", "here is"], 50)
        || keyword_within(
            &head,
            &[
                "translation",
                "translated",
                "rewritten",
                "corrected",
                "cleaned",
                "polished",
                "output",
                "result",
                "reply",
                "response",
                "version",
            ],
            30,
            20,
        )
        || keyword_within(
            &head,
            &["翻译", "译文", "重写", "输出", "结果", "回复"],
            20,
            12,
        )
        || leads_with(&head, &["这是", "以下是", "以下为"], 24);
    if !matched {
        return text;
    }
    text[at + sep.len_utf8()..].trim_start_matches(is_space)
}

/// `_RE_FENCE.match(text).group(1)`: a whole-text fenced block's body.
fn fence_body(text: &str) -> Option<&str> {
    let rest = text.strip_prefix(FENCE)?;
    let lang = rest
        .find(|c: char| !(c.is_ascii_alphanumeric() || matches!(c, '_' | '+' | '-')))
        .unwrap_or(rest.len());
    let body = rest[lang..].strip_prefix('\n')?;
    let body = body.strip_suffix(FENCE)?;
    // The lazy body leaves an optional final newline to `\n?`.
    Some(body.strip_suffix('\n').unwrap_or(body))
}

/// Defensively normalize LLM output into plain typeable text.
pub fn clean_output(text: &str) -> String {
    let mut text = drop_think_blocks(text);
    if let Some(i) = text.find(THINK_CLOSE) {
        // unmatched leading reasoning block
        text = text[i + THINK_CLOSE.len()..].to_owned();
    }
    let mut text = strip(&text);
    if let Some(body) = fence_body(text) {
        text = strip(body);
    }
    let stripped = strip(strip_preamble(text));
    if !stripped.is_empty() {
        // never strip the whole output down to nothing
        text = stripped;
    }
    for (open, close) in [('"', '"'), ('\'', '\''), ('“', '”')] {
        let mut cs = text.chars();
        let (first, last) = (cs.next(), cs.next_back());
        if first == Some(open) && last == Some(close) {
            let inner = &text[open.len_utf8()..text.len() - close.len_utf8()];
            return strip(inner).to_owned();
        }
    }
    text.to_owned()
}

/// Best-effort clean of an IN-PROGRESS streamed output.
///
/// Returns (text_safe_to_show_so_far, is_revise). Conservative where the
/// stream could still change meaning (partial marker, unclosed think block,
/// unterminated fence header); the final authoritative sync with
/// [`clean_output`] fixes anything this lets through; the correcting
/// emitter absorbs the difference with backspaces.
pub fn clean_partial(raw: &str) -> (String, bool) {
    let mut text = raw.trim_start_matches(is_space);
    if text.chars().count() < REVISE_MARKER.len() && REVISE_MARKER.starts_with(text) {
        return (String::new(), false); // could still become the marker: hold
    }
    let mut revise = false;
    if let Some(rest) = text.strip_prefix(REVISE_MARKER) {
        revise = true;
        text = rest.trim_start_matches(is_space);
    }
    let dropped = drop_think_blocks(text);
    let mut text = dropped.as_str();
    if let Some(i) = text.find(THINK_OPEN) {
        text = &text[..i]; // unclosed block: hold its content
    } else if let Some(i) = text.find(THINK_CLOSE) {
        text = &text[i + THINK_CLOSE.len()..]; // orphan close
    }
    text = text.trim_start_matches(is_space);
    if text.starts_with('`') {
        match text.find('\n') {
            Some(nl) if text.starts_with(FENCE) => text = &text[nl + 1..],
            _ if text.chars().count() <= 3 => return (String::new(), revise), // a fence opening?
            _ => {}
        }
    }
    let stripped = strip_preamble(text);
    if stripped.len() != text.len() {
        text = stripped.trim_start_matches(is_space);
    }
    let text = text.trim_end_matches('`').trim_end_matches(is_space);
    (text.to_owned(), revise)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cleans_output() {
        assert_eq!(
            clean_output("<think>hmm\nokay</think>Hello there."),
            "Hello there."
        );
        assert_eq!(clean_output("a<think>x</think>b<think>y</think>c"), "abc");
        assert_eq!(
            clean_output("some reasoning...</think>\nFinal text."),
            "Final text."
        );
        assert_eq!(clean_output("```\nhello world\n```"), "hello world");
        assert_eq!(clean_output("```text\nhello\n```"), "hello");
        assert_eq!(clean_output("\"Hello there.\""), "Hello there.");
        assert_eq!(clean_output("“Hello.”"), "Hello.");
        assert_eq!(clean_output("He said \"hi\" to me"), "He said \"hi\" to me");
        assert_eq!(clean_output("  Fix the bug.  "), "Fix the bug.");
    }

    #[test]
    fn strips_preambles_only_when_keyworded() {
        assert_eq!(clean_output("这是中文翻译：你好"), "你好");
        assert_eq!(
            clean_output("Here is the translation: Bonjour."),
            "Bonjour."
        );
        assert_eq!(clean_output("Sure, here you go: The fix."), "The fix.");
        assert_eq!(clean_output("以下是翻译：你好。"), "你好。");
        assert_eq!(clean_output("Note: buy milk"), "Note: buy milk");
        assert_eq!(clean_output("Meeting at 3:30 pm"), "Meeting at 3:30 pm");
        assert_eq!(clean_output("Translation:"), "Translation:");
    }

    #[test]
    fn partial_holds_ambiguous_prefixes() {
        assert_eq!(clean_partial("@@RE"), (String::new(), false));
        assert_eq!(clean_partial("@@REVISE@@ Hi"), ("Hi".into(), true));
        assert_eq!(clean_partial("Hi <think>x"), ("Hi".into(), false));
        assert_eq!(clean_partial("``"), (String::new(), false));
        assert_eq!(clean_partial("```py\nx = 1\n``"), ("x = 1".into(), false));
    }

    #[test]
    fn truncates_like_python_slices() {
        assert_eq!(truncate("abcdef", 3), "abc…[truncated]");
        assert_eq!(truncate("abc", 3), "abc");
        assert_eq!(truncate("abcdef", -2), "abcd…[truncated]");
    }
}
