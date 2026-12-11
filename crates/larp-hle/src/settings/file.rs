//! The settings file: an ini of `key = value` lines under `[section]`
//! headers, with `;` or `#` comments. Kept as its lines, so that a value
//! changed from the menu replaces its one line and every comment stays.

use larp_game::settings::{Page, SETTINGS, Setting, When};

pub(super) struct File {
    lines: Vec<String>,
}

/// One `key = value` line: its number (from 1), the key and the value,
/// trimmed, without an inline comment.
pub(super) struct Entry<'a> {
    pub(super) line: usize,
    pub(super) key: &'a str,
    pub(super) value: &'a str,
}

/// A line's key and value, if it is a `key = value` line.
fn entry(line: &str) -> Option<(&str, &str)> {
    let t = line.trim();
    if t.is_empty() || t.starts_with([';', '#', '[']) {
        return None;
    }
    let (key, value) = t.split_once('=')?;
    let value = value.split([';', '#']).next().unwrap_or("");
    Some((key.trim(), value.trim()))
}

/// A `key = value` line's inline comment, from its `;` or `#` on (what
/// [`entry`] leaves out of the value), trailing spaces left out.
fn inline_comment(line: &str) -> Option<&str> {
    let (_, value) = line.split_once('=')?;
    let at = value.find([';', '#'])?;
    Some(value[at..].trim_end())
}

/// The section a page's options are in.
pub(super) fn section(page: Page) -> &'static str {
    match page {
        Page::Picture => "picture",
        Page::Untested => "untested",
    }
}

impl File {
    pub(super) fn parse(text: &str) -> File {
        // A byte order mark (an editor's "UTF-8 with BOM") would otherwise
        // stay on the first line and hide its key, as `controls.ini` skips it.
        File {
            lines: text
                .trim_start_matches('\u{FEFF}')
                .lines()
                .map(|l| match entry(l).and_then(|(k, _)| larp_game::settings::renamed_key(k).map(|new| (k, new))) {
                    // An option's old key is read, and saved again, as its current one.
                    Some((old, new)) => l.replacen(old, new, 1),
                    None => l.to_owned(),
                })
                .collect(),
        }
    }

    /// Lines that are not entries, comments, blank or a section header.
    pub(super) fn strays(&self) -> impl Iterator<Item = usize> + '_ {
        self.lines.iter().enumerate().filter_map(|(i, l)| {
            let t = l.trim();
            let plain = t.is_empty()
                || t.starts_with([';', '#'])
                || (t.starts_with('[') && t.ends_with(']'));
            (!plain && entry(l).is_none()).then_some(i + 1)
        })
    }

    pub(super) fn entries(&self) -> impl Iterator<Item = Entry<'_>> {
        self.lines.iter().enumerate().filter_map(|(i, l)| {
            entry(l).map(|(key, value)| Entry {
                line: i + 1,
                key,
                value,
            })
        })
    }

    /// `key = value` in place of the key's last line; a key the file does
    /// not have goes at the end of its section, a section it does not have
    /// at the end of the file. The replaced line's inline comment stays
    /// after the new value.
    pub(super) fn set(&mut self, key: &str, value: &str, page: Page) {
        let line = format!("{key} = {value}");
        if let Some(i) = self
            .lines
            .iter()
            .rposition(|l| entry(l).is_some_and(|(k, _)| k == key))
        {
            self.lines[i] = match inline_comment(&self.lines[i]) {
                Some(comment) => format!("{line} {comment}"),
                None => line,
            };
            return;
        }
        let header = format!("[{}]", section(page));
        match self.lines.iter().position(|l| l.trim() == header) {
            Some(start) => {
                // After the section's last entry, or its header.
                let end = self.lines[start + 1..]
                    .iter()
                    .position(|l| l.trim().starts_with('['))
                    .map_or(self.lines.len(), |n| start + 1 + n);
                let after = (start + 1..end)
                    .rev()
                    .find(|&i| entry(&self.lines[i]).is_some())
                    .unwrap_or(start);
                self.lines.insert(after + 1, line);
            }
            None => {
                self.lines.push(String::new());
                self.lines.push(header);
                self.lines.push(line);
            }
        }
    }

    /// `xess_fg = <value>`, XeSS frame generation's own row in files of the
    /// builds before it was a frame generator: taken out with its comment,
    /// and a multiplier (`2x` to `4x`) given to the rows that now choose it,
    /// `frame_generator = xess` and `frame_generation = <multiplier>`, so the
    /// next start runs what the file asked for. What it did, for the log;
    /// none without such a line.
    pub(super) fn migrate_xess_fg(&mut self) -> Option<String> {
        let value = self.entries().filter(|e| e.key == "xess_fg").last()?.value.to_owned();
        while let Some(i) = self.lines.iter().position(|l| entry(l).is_some_and(|(k, _)| k == "xess_fg")) {
            // The comment the default file wrote above it, and the blank line before that.
            let mut from = i;
            while from > 0 && self.lines[from - 1].trim_start().starts_with(';') {
                from -= 1;
            }
            if from == i || !self.lines[from].trim_start().starts_with("; XeSS Frame Generation.") {
                from = i;
            } else if from > 0 && self.lines[from - 1].trim().is_empty() {
                from -= 1;
            }
            self.lines.drain(from..=i);
        }
        // The frame generator's comment of the default file, which listed the
        // generators before XeSS was one.
        for l in &mut self.lines {
            if l.trim() == "; Values: default, dlss, fsr, mvfg, ditto. Takes effect at once. LARP_FRAME_GENERATOR wins over it." {
                *l = "; Values: default, dlss, fsr, mvfg, ditto, xess. Takes effect at once (xess at the next start). LARP_FRAME_GENERATOR wins over it.".to_owned();
            }
        }
        let multiplier = value.trim_end_matches(['x', 'X']).parse::<u32>().ok().filter(|m| (2..=4).contains(m));
        Some(match multiplier {
            Some(m) => {
                self.set("frame_generator", "xess", Page::Picture);
                self.set("frame_generation", &format!("{m}x"), Page::Picture);
                format!("xess_fg = {value} is now frame_generator = xess and frame_generation = {m}x")
            }
            None => format!("xess_fg = {value} taken out (Intel XeSS is now a choice of frame_generator)"),
        })
    }

    pub(super) fn text(&self) -> String {
        let mut text = self.lines.join("\n");
        text.push('\n');
        text
    }
}

/// The values an option takes, for its comment and for a warning.
pub(super) fn values(setting: &Setting) -> String {
    let numbers: Vec<Option<i64>> = setting
        .choices
        .iter()
        .map(|c| c.text.parse::<i64>().ok().filter(|&n| n as f64 == c.value))
        .collect();
    let consecutive = numbers.len() > 4
        && numbers.iter().all(Option::is_some)
        && numbers
            .windows(2)
            .all(|w| w[1].unwrap() == w[0].unwrap() + 1);
    if consecutive {
        return format!(
            "default, {} to {}",
            setting.choices[0].text,
            setting.choices[setting.choices.len() - 1].text
        );
    }
    let mut out = String::from("default");
    for c in setting.choices {
        out.push_str(", ");
        out.push_str(c.text);
    }
    out
}

/// When a change takes effect, as the file's comments say it (always English).
pub(super) fn when(when: When) -> String {
    match when {
        When::Now => "Takes effect at once.".into(),
        When::Reset => "Takes effect at once: the title makes its renderer's resources again.".into(),
        When::Start(why) => format!("Takes effect at the next start ({why})."),
    }
}

/// Localised version of [`when`] for the F10 overlay menu.
pub(super) fn when_localized(when: When) -> String {
    match when {
        When::Now => larp_core::i18n::text("menu.effect.now").to_owned(),
        When::Reset => larp_core::i18n::text("menu.effect.reset").to_owned(),
        When::Start(why) => larp_core::i18n::format("menu.effect.start", &[&localize_start_reason(why)]),
    }
}

fn localize_start_reason(why: &str) -> &str {
    let key = match why {
        "the title makes its window and back buffers at this size once, at start" => "setting.start_reason.resolution",
        "no hook of the condition of the settings manager's update" => "setting.start_reason.no_update_hook",
        "neither DLSS nor FSR is there, or no hook of the title's frame reset" => "setting.start_reason.no_upscaler_or_reset",
        super::fg::XESS_REASON => "setting.start_reason.xefg",
        _ => return why,
    };
    larp_core::i18n::text(key)
}

/// The file as it is written when there is none: every option at its
/// default, which leaves the title's own values.
pub(super) fn default_text() -> String {
    let mut out = String::from(
        "; The compatibility layer's settings for this title: the title's graphics settings, which the
; console build has no menu for, and the layer's own options.
;
; `default` leaves the title's own value (the layer's, for one of the layer's options): with every key at
; default this file changes nothing. The menu over the game (F10) shows the same options and writes
; each change here at once, keeping these comments. An environment variable that sets the same thing
; (each option's comment names it) wins over this file. Unknown keys and values not listed are
; reported in the log and ignored.
",
    );
    for page in [Page::Picture, Page::Untested] {
        out.push('\n');
        match page {
            Page::Picture => out.push_str("; Settings whose effect was read in the title's code.\n"),
            Page::Untested => out.push_str(
                "; Untested: settings the title reads whose effect on this host is not known. Quality levels:\n\
                 ; low, medium, high, ultra.\n",
            ),
        }
        out.push_str(&format!("[{}]\n", section(page)));
        for s in SETTINGS.iter().filter(|s| s.page == page) {
            out.push('\n');
            out.push_str(&format!("; {}. {}\n", s.label, s.about));
            let mut tail = format!("Values: {}. {}", values(s), when(s.when));
            if let Some(var) = s.env {
                tail.push_str(&format!(" {var} wins over it."));
            }
            out.push_str(&format!("; {tail}\n"));
            out.push_str(&format!("{} = default\n", s.key));
        }
    }
    // The layer's own keys (`super::LAYER_KEYS`), not in the menu.
    out.push_str(
        "\n; Layer settings read at startup.\n\
         [layer]\n\
         \n\
         ; Pipeline cache folder. Where compiled pipelines (the driver's blobs) and the lists of the title's\n\
         ; pipelines are kept, in place of the `pipelines` folder of the cache. A path with `;` or `#` in it\n\
         ; cannot be written here (the variable takes any).\n\
         ; Values: default, a folder's path. Takes effect at the next start. LARP_PIPELINE_CACHE_DIR wins over it.\n\
         pipeline_cache_dir = default\n\
         \n\
         ; Keep warmed graphics pipelines resident in system RAM. Enable only on PCs with 64 GB\n\
         ; or more of installed system RAM and sufficient commit headroom.\n\
         ; Values: default (off), off, on. Takes effect at the next start. LARP_KEEP_GRAPHICS_PIPELINES wins.\n\
         keep_graphics_pipelines = default\n",
    );
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_byte_order_mark_does_not_hide_the_first_line() {
        // Notepad's "UTF-8 with BOM" and PowerShell 5's `-Encoding UTF8`
        // start the file with U+FEFF.
        let file = File::parse("\u{FEFF}upscaler = fsr ; comment\n[picture]\nreflex = on\n");
        let entries: Vec<(&str, &str)> = file.entries().map(|e| (e.key, e.value)).collect();
        assert_eq!(entries, [("upscaler", "fsr"), ("reflex", "on")]);
        assert_eq!(file.strays().count(), 0);

        let commented = File::parse("\u{FEFF}; The settings\n[picture]\n");
        assert_eq!(commented.strays().count(), 0);
    }

    #[test]
    fn an_old_key_is_read_and_saved_as_the_current_one() {
        let mut file = File::parse("[untested]\ntex_lod_scale_buildings = 0.75 ; mine\nlod_scale = 2\n");
        let keys: Vec<(String, String)> = file.entries().map(|e| (e.key.to_owned(), e.value.to_owned())).collect();
        assert_eq!(keys[0], ("texture_distance_buildings".to_owned(), "0.75".to_owned()));
        assert_eq!(keys[1], ("object_detail_distance".to_owned(), "2".to_owned()));
        file.set("texture_distance_buildings", "1", Page::Untested);
        assert_eq!(
            file.text(),
            "[untested]\ntexture_distance_buildings = 1 ; mine\nobject_detail_distance = 2\n"
        );
    }

    /// The default file of the builds with XeSS's own row, its comments as written.
    fn with_xess_row(generator: &str, generation: &str, xess: &str) -> String {
        format!(
            "[picture]\n\n; Frame generation. Pictures generated.\n; Values: default, off, 2x, 3x, 4x, 5x, 6x. Takes effect at once. LARP_FRAME_GENERATION wins over it.\n\
             frame_generation = {generation}\n\n; Frame generator. What generates.\n\
             ; Values: default, dlss, fsr, mvfg, ditto. Takes effect at once. LARP_FRAME_GENERATOR wins over it.\n\
             frame_generator = {generator}\n\n; XeSS Frame Generation. Use Intel XeSS frame generation instead.\n\
             ; Values: default, off, 2x, 3x, 4x. Takes effect at the next start (XeSS frame generation requires its own swap chain). LARP_XESS_FG wins over it.\n\
             xess_fg = {xess}\n\n; NVIDIA Reflex. The driver.\nreflex = default\n"
        )
    }

    fn values_of(file: &File) -> Vec<(String, String)> {
        file.entries().map(|e| (e.key.to_owned(), e.value.to_owned())).collect()
    }

    #[test]
    fn xess_fg_on_becomes_the_xess_frame_generator_at_its_multiplier() {
        for (xess, generation) in [("2x", "2x"), ("3X", "3x"), ("4", "4x")] {
            let mut file = File::parse(&with_xess_row("fsr", "off", xess));
            let said = file.migrate_xess_fg().expect("moved");
            assert!(said.contains("frame_generator = xess"), "{said}");
            assert_eq!(
                values_of(&file),
                [
                    ("frame_generation".to_owned(), generation.to_owned()),
                    ("frame_generator".to_owned(), "xess".to_owned()),
                    ("reflex".to_owned(), "default".to_owned()),
                ],
                "{xess}"
            );
            let text = file.text();
            assert!(!text.contains("XeSS Frame Generation") && !text.contains("xess_fg"), "{text}");
            assert!(text.contains("dlss, fsr, mvfg, ditto, xess."), "{text}");
            assert!(text.contains("xess\n\n; NVIDIA Reflex"), "one blank line kept between options: {text}");
            // Moved once: the next start reads it as it is.
            assert_eq!(file.migrate_xess_fg(), None);
        }
    }

    #[test]
    fn xess_fg_off_or_default_is_taken_out_and_nothing_else_changes() {
        for xess in ["off", "default", "0", "junk"] {
            let mut file = File::parse(&with_xess_row("fsr", "3x", xess));
            assert!(file.migrate_xess_fg().is_some());
            assert_eq!(
                values_of(&file),
                [
                    ("frame_generation".to_owned(), "3x".to_owned()),
                    ("frame_generator".to_owned(), "fsr".to_owned()),
                    ("reflex".to_owned(), "default".to_owned()),
                ],
                "{xess}"
            );
        }
    }

    #[test]
    fn a_hand_written_xess_fg_line_goes_without_the_comment_of_another_option() {
        let mut file = File::parse("[picture]\n; mine, keep\nxess_fg = 2x ; on\nreflex = on\n");
        file.migrate_xess_fg();
        assert_eq!(file.text(), "[picture]\n; mine, keep\nreflex = on\nframe_generator = xess\nframe_generation = 2x\n");
        assert_eq!(File::parse("[picture]\nreflex = on\n").migrate_xess_fg(), None);
    }

    #[test]
    fn a_value_changed_from_the_menu_keeps_its_lines_comment() {
        let mut file = File::parse("[picture]\nupscaler = fsr ; best on my card\nreflex = on # boost stutters\nsharpening = 0.5\n");
        file.set("upscaler", "dlss", Page::Picture);
        file.set("reflex", "off", Page::Picture);
        file.set("sharpening", "0.2", Page::Picture);
        assert_eq!(
            file.text(),
            "[picture]\nupscaler = dlss ; best on my card\nreflex = off # boost stutters\nsharpening = 0.2\n"
        );
        let entries: Vec<(&str, &str)> = file.entries().map(|e| (e.key, e.value)).collect();
        assert_eq!(entries, [("upscaler", "dlss"), ("reflex", "off"), ("sharpening", "0.2")]);
    }
}
