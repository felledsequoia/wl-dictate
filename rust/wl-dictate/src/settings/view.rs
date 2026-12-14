//! Plain data the UI layer renders: pages of cards of rows. Kept free of
//! slint types so the form logic is unit-testable.

/// Mirrors the slint `Row` struct (kind: bool number line choice combo text
/// button file linebutton pickeradd note).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct RowView {
    pub id: i32,
    pub kind: &'static str,
    pub label: String,
    pub help: String,
    pub text: String,
    pub on: bool,
    pub choices: Vec<String>,
    pub index: i32,
    pub placeholder: String,
    pub secret: bool,
    pub caption: String,
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct GroupView {
    pub title: String,
    pub rows: Vec<RowView>,
    /// No dividers between rows (the extra cards of the Python window).
    pub plain: bool,
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct PageView {
    pub title: String,
    pub subtitle: String,
    pub groups: Vec<GroupView>,
}

impl RowView {
    pub fn new(id: usize, kind: &'static str, label: &str) -> Self {
        Self {
            id: id as i32,
            kind,
            label: label.to_owned(),
            ..Self::default()
        }
    }

    pub fn help(mut self, help: &str) -> Self {
        self.help = help.to_owned();
        self
    }

    pub fn text(mut self, text: &str) -> Self {
        self.text = text.to_owned();
        self
    }

    pub fn placeholder(mut self, p: &str) -> Self {
        self.placeholder = p.to_owned();
        self
    }

    pub fn caption(mut self, c: &str) -> Self {
        self.caption = c.to_owned();
        self
    }

    pub fn choices(mut self, labels: Vec<String>, index: usize) -> Self {
        self.choices = labels;
        self.index = index as i32;
        self
    }
}
