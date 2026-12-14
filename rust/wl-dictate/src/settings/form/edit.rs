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
            self.fields[id].val = Val::Text(text.to_owned());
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
        match id.checked_sub(self.fields.len()) {
            Some(X_ADD) => Effect::AskName,
            Some(X_STORE) => self.store_key(),
            Some(X_OPEN) => Effect::Open(self.files.config.clone()),
            Some(X_LOG) => Effect::Open(self.files.log.clone()),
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
}
