//! Edits: what each widget callback does to the form.

use super::*;

impl Form {
    fn field_mut(&mut self, id: i32) -> Option<&mut Field> {
        self.fields.get_mut(usize::try_from(id).ok()?)
    }

    pub fn toggled(&mut self, id: i32, on: bool) {
        if let Some(f) = self.field_mut(id) {
            f.val = Val::Bool(on);
        }
    }

    pub fn number_edited(&mut self, id: i32, text: &str) {
        if let Some(f) = self.field_mut(id) {
            f.edit_number(text);
        }
    }

    pub fn number_commit(&mut self, id: i32, text: &str) -> String {
        self.field_mut(id)
            .map_or_else(String::new, |f| f.commit_number(text))
    }

    pub fn number_step(&mut self, id: i32, dir: i32) -> String {
        self.field_mut(id).map_or_else(String::new, |f| f.step(dir))
    }

    pub fn text_edited(&mut self, id: i32, text: &str) {
        let Ok(id) = usize::try_from(id) else { return };
        if id < self.fields.len() {
            let f = &mut self.fields[id];
            if f.s.kind == Kind::Duration {
                f.edit_duration(text);
            } else {
                f.val = Val::Text(text.to_owned());
            }
            return;
        }
        match id - self.fields.len() {
            x if (X_FIELD..X_FIELD + PROFILE_FIELDS.len()).contains(&x) => {
                self.prof.set(PROFILE_FIELDS[x - X_FIELD].0, text);
            }
            X_KEY => self.key_input = text.to_owned(),
            _ => {}
        }
    }

    pub fn chosen(&mut self, id: i32, index: i32) -> Effect {
        let (Ok(id), Ok(i)) = (usize::try_from(id), usize::try_from(index)) else {
            return Effect::None;
        };
        if id < self.fields.len() {
            return self.choose_field(id, i);
        }
        match id - self.fields.len() {
            X_PICKER if i < self.prof.map.len() => {
                self.prof.shown = i;
                Effect::Rebuild
            }
            X_BACKEND if i < BACKENDS.len() => {
                self.prof.set("backend", BACKENDS[i].0);
                Effect::None
            }
            _ => Effect::None,
        }
    }

    fn choose_field(&mut self, id: usize, i: usize) -> Effect {
        let f = &mut self.fields[id];
        if f.s.kind == Kind::Hotkey {
            f.val = Val::Text(String::new()); // the row's Clear button: off
            return Effect::Rebuild;
        }
        if f.s.kind == Kind::Duration {
            f.pick_duration(i);
            return Effect::Rebuild;
        }
        let Some((value, label)) = f.choices.get(i).cloned() else {
            return Effect::None;
        };
        if f.s.kind == Kind::Combo {
            f.val = Val::Text(value.unwrap_or(label));
            return Effect::Rebuild;
        }
        f.val = Val::Pick(i);
        Effect::None
    }

    pub fn pressed(&mut self, id: i32) -> Effect {
        let Ok(id) = usize::try_from(id) else {
            return Effect::None;
        };
        if self
            .fields
            .get(id)
            .is_some_and(|f| f.s.kind == Kind::Hotkey)
        {
            return Effect::CaptureKey(id);
        }
        match id.checked_sub(self.fields.len()) {
            Some(X_ADD) => Effect::AskName,
            Some(X_STORE) => self.store_key(),
            Some(X_OPEN) => Effect::Open(self.files.config.clone()),
            Some(X_LOG) => Effect::Open(self.files.log.clone()),
            Some(X_LEX_OPEN) => self.open_words_file(),
            Some(X_LEX_BROWSE) => Effect::Browse(self.words_dir()),
            Some(X_LEX_RESET) => self.set_words_file(""),
            Some(n) if (X_LINKS..X_LINKS + links::LINKS.len()).contains(&n) => {
                links::url(n - X_LINKS).map_or(Effect::None, |u| Effect::Open(u.to_owned()))
            }
            _ => Effect::None,
        }
    }

    /// The capture overlay produced `combo` (empty = off) for field `id`.
    pub fn hotkey_captured(&mut self, id: usize, combo: &str) -> Effect {
        match self.fields.get_mut(id) {
            Some(f) if f.s.kind == Kind::Hotkey => {
                f.val = Val::Text(combo.to_owned());
                Effect::Rebuild
            }
            _ => Effect::None,
        }
    }

    /// `ProfileCard._add` once the name is known.
    pub fn add_profile(&mut self, name: &str) -> Effect {
        if !self.prof.add(name) {
            return Effect::None;
        }
        self.refresh_profile_choices();
        Effect::Rebuild
    }

    fn store_key(&mut self) -> Effect {
        let cloud = cloud_of(&self.current());
        let file = get(&cloud, "api_key_file")
            .map_or("", Raw::as_str)
            .to_owned();
        let key = self.key_input.trim().to_owned();
        if key.is_empty() || file.is_empty() {
            self.key_note = KEY_HINT.to_owned();
        } else if let Err(e) = write_key_file(&file, &key) {
            let why = e.to_string();
            let why = why.split(" (os error").next().unwrap_or(&why).to_owned();
            self.key_note = format!("Could not write the key file: {why}");
        } else {
            self.key_input.clear(); // never keep a typed secret around
            self.key_note = format!("{} Restart applies it.", key_status(&cloud));
        }
        Effect::Rebuild
    }

    fn lex_index(&self) -> Option<usize> {
        self.fields.iter().position(|f| f.s.path == LEX_PATH)
    }

    fn words_setting(&self) -> String {
        self.lex_index()
            .map_or_else(String::new, |i| self.fields[i].text().trim().to_owned())
    }

    /// The folder the file dialog starts in: the file's own, else the data dir.
    fn words_dir(&self) -> String {
        let path = effective_words_path(&self.words_setting());
        let dir = path.parent().map(|d| d.display().to_string());
        dir.unwrap_or_default()
    }

    /// Open: make the file (empty, mode 0600) when missing, then hand it to
    /// the desktop's editor.
    fn open_words_file(&mut self) -> Effect {
        let path = effective_words_path(&self.words_setting());
        match ensure_words_file(&path) {
            Ok(()) => {
                self.lex_note.clear();
                Effect::Open(path.display().to_string())
            }
            Err(e) => {
                let why = e.to_string();
                let why = why.split(" (os error").next().unwrap_or(&why).to_owned();
                self.lex_note = format!("Could not create {}: {why}", path.display());
                Effect::Rebuild
            }
        }
    }

    fn set_words_file(&mut self, path: &str) -> Effect {
        if let Some(i) = self.lex_index() {
            self.fields[i].val = Val::Text(path.to_owned());
            self.lex_note.clear();
        }
        Effect::Rebuild
    }

    /// The file dialog returned `path`: use it, and turn the mined words on.
    pub fn words_file_picked(&mut self, path: &str) -> Effect {
        if let Some(i) = self.fields.iter().position(|f| f.s.path == LEX_SWITCH) {
            self.fields[i].val = Val::Bool(true);
        }
        self.set_words_file(path)
    }
}
