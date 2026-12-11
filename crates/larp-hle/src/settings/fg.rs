//! Frame generation as one choice: the `frame_generator` row names the
//! generator (DLSS, FSR, MVFG, DittoSR or Intel XeSS), the
//! `frame_generation` row how many frames it makes. One generator runs at a
//! time.
//!
//! The layer's own generators (`larp_gpu::dlssfg`) switch at once. Intel
//! XeSS (`larp_gpu::xefg`) is a swap chain made in place of ours at the
//! start, so a switch to it or away from it takes a restart; until then
//! frame generation is off, so that no two generators ever run, and the
//! menu says what runs now and what the next start runs. While XeSS runs,
//! off and on again pause and resume it at once; another multiplier takes a
//! restart (the swap chain's is set as it is made).
//!
//! Older files had XeSS as a row of its own (`xess_fg = 2x`), and
//! `LARP_XESS_FG` still asks for it ([`file::File::migrate_xess_fg`],
//! [`xess_env`]).

use larp_game::settings::{Target, When};

use super::{Opt, Pick, State};

/// The `frame_generator` choice's value of Intel XeSS.
pub(super) const XESS: f64 = 5.0;

/// Why a switch to or from XeSS waits for the next start.
pub(super) const XESS_REASON: &str = "Intel XeSS makes the swap chain at the start";

/// `LARP_XESS_FG`, which asked for XeSS frame generation before it was a
/// choice of the frame generator, and still does.
pub(super) const XESS_VAR: &str = "LARP_XESS_FG";

/// A generator as the `frame_generator` row names it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Gen {
    /// The default: DLSS where the card has it, else FSR.
    Auto,
    Dlss,
    Fsr,
    Mvfg,
    Ditto,
    Xess,
}

impl Gen {
    /// The generator of the row's value (`None`: its default).
    pub(super) fn of(value: Option<f64>) -> Gen {
        match value.map(|v| v.round() as i64) {
            Some(1) => Gen::Dlss,
            Some(2) => Gen::Fsr,
            Some(3) => Gen::Mvfg,
            Some(4) => Gen::Ditto,
            Some(5) => Gen::Xess,
            _ => Gen::Auto,
        }
    }

    /// What `larp_gpu::dlssfg::ask_generator` takes for it.
    fn layer_number(self) -> Option<u32> {
        match self {
            Gen::Dlss => Some(1),
            Gen::Fsr => Some(2),
            Gen::Mvfg => Some(3),
            Gen::Ditto => Some(4),
            Gen::Auto | Gen::Xess => None,
        }
    }

    fn name(self) -> String {
        match self {
            Gen::Auto => larp_core::i18n::text("menu.default.dlss_or_fsr").to_owned(),
            Gen::Dlss => "DLSS".to_owned(),
            Gen::Fsr => "FSR".to_owned(),
            Gen::Mvfg => "MVFG".to_owned(),
            Gen::Ditto => "DittoSR".to_owned(),
            Gen::Xess => larp_core::i18n::text("menu.choice.xefg").to_owned(),
        }
    }
}

/// A frame generation choice: the generator and the frames it generates to
/// each of the title's (0: off; the `frame_generation` row's value).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Fg {
    pub(super) generator: Gen,
    pub(super) count: u32,
}

/// How Intel's swap chain stands in this run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Chain {
    /// Not asked for at the start: the swap chain is the layer's.
    Ours,
    /// Asked for at the start with this multiplier, not made yet.
    Asked(u32),
    /// Made: the multiplier it was made with, and the most the card offers.
    Made { multiplier: u32, most: u32 },
    /// Asked for, but it could not be made (`larp_gpu::xefg::failed`).
    Failed,
}

impl Chain {
    /// As `larp_gpu::xefg` has it now.
    pub(super) fn now() -> Chain {
        let asked = larp_gpu::xefg::asked_at_start();
        match (larp_gpu::xefg::swap_chain_multiplier(), larp_gpu::xefg::failed()) {
            (Some(multiplier), _) => Chain::Made { multiplier, most: larp_gpu::xefg::most().unwrap_or(multiplier) },
            (None, Some(_)) if asked != 0 => Chain::Failed,
            (None, _) if asked != 0 => Chain::Asked(asked),
            _ => Chain::Ours,
        }
    }

    /// The multiplier Intel's swap chain runs with in this run, if it is (to be) Intel's.
    fn multiplier(self) -> Option<u32> {
        match self {
            Chain::Asked(m) | Chain::Made { multiplier: m, .. } => Some(m),
            Chain::Ours | Chain::Failed => None,
        }
    }

    fn most(self) -> Option<u32> {
        match self {
            Chain::Made { most, .. } => Some(most),
            _ => None,
        }
    }
}

/// The multiplier XeSS runs `count` frames to each of the title's at: at
/// most 4x, and at most what the card offers where that is known.
pub(super) fn xess_multiplier(count: u32, most: Option<u32>) -> u32 {
    (count + 1).min(larp_gpu::xefg::MOST_MULTIPLIER).min(most.unwrap_or(u32::MAX)).max(2)
}

/// What runs in this run for a choice, and what waits for the next start.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Plan {
    /// Given to the layer's own generators (`larp_gpu::dlssfg`): which, and
    /// how many frames (0: none).
    pub(super) layer: (Gen, u32),
    /// Intel's swap chain generates (else it presents the frames as they are).
    pub(super) xess_on: bool,
    /// What generates now (count 0: nothing).
    pub(super) now: Fg,
    /// What the next start runs, XeSS's multiplier within what it offers.
    pub(super) next: Fg,
    /// The generator's change waits for the next start.
    pub(super) generator_restart: bool,
    /// The multiplier's change waits for the next start.
    pub(super) count_restart: bool,
}

const OFF: Fg = Fg { generator: Gen::Auto, count: 0 };

/// The plan for the choice `wanted` while Intel's swap chain stands as `chain`.
pub(super) fn plan(wanted: Fg, chain: Chain) -> Plan {
    let most = chain.most();
    let next = match wanted.generator {
        Gen::Xess if wanted.count > 0 => Fg { generator: Gen::Xess, count: xess_multiplier(wanted.count, most) - 1 },
        _ => wanted,
    };
    let none = Plan { layer: (Gen::Auto, 0), xess_on: false, now: OFF, next, generator_restart: false, count_restart: false };
    match (chain.multiplier(), wanted.generator) {
        // Intel's swap chain presents and XeSS is chosen: off pauses it at
        // once, on resumes it at the swap chain's multiplier; another
        // multiplier takes a restart.
        (Some(m), Gen::Xess) if wanted.count > 0 => Plan {
            xess_on: true,
            now: Fg { generator: Gen::Xess, count: m - 1 },
            count_restart: xess_multiplier(wanted.count, most) != m,
            ..none
        },
        (Some(_), Gen::Xess) => none,
        // Away from XeSS: off until the restart (the layer's generators do
        // not present through Intel's swap chain). With frame generation off
        // there is nothing to wait for: off now and after.
        (Some(_), _) => Plan { generator_restart: wanted.count > 0, ..none },
        // To XeSS: off until the restart, which makes Intel's swap chain.
        (None, Gen::Xess) => Plan { generator_restart: wanted.count > 0 && chain != Chain::Failed, ..none },
        // The layer's own, switched at once.
        (None, generator) => Plan { layer: (generator, wanted.count), now: wanted, ..none },
    }
}

/// The two rows' indexes, if both are there.
fn rows(s: &State) -> Option<(usize, usize)> {
    let at = |t: Target| s.opts.iter().position(|o| o.def.target == t);
    Some((at(Target::FrameGenerator)?, at(Target::FrameGeneration)?))
}

/// An option's value as chosen now: the environment's, else the file's.
fn chosen(o: &Opt, pick: Pick) -> Option<f64> {
    o.env.as_ref().map(|e| e.1).or_else(|| pick.map(|i| o.def.choices[i].value))
}

/// The choice as the rows stand, with option `o` given `pick` instead.
fn wanted_with(s: &State, o: usize, pick: Pick) -> Option<Fg> {
    let (g, n) = rows(s)?;
    let value = |i: usize| chosen(&s.opts[i], if i == o { pick } else { s.opts[i].wanted });
    Some(Fg { generator: Gen::of(value(g)), count: value(n).unwrap_or(0.0).round().max(0.0) as u32 })
}

/// The choice as the rows stand.
pub(super) fn wanted(s: &State) -> Option<Fg> {
    wanted_with(s, usize::MAX, None)
}

/// The choice this run started with (what [`super::load`] gave the layer).
pub(super) fn at_start(s: &State) -> Option<Fg> {
    let (g, n) = rows(s)?;
    let value = |i: usize| s.opts[i].written();
    Some(Fg { generator: Gen::of(value(g)), count: value(n).unwrap_or(0.0).round().max(0.0) as u32 })
}

/// XeSS is the frame generator chosen (for the next start): the pacing row
/// then has nothing to pick.
pub(super) fn xess_chosen(s: &State) -> bool {
    wanted(s).is_some_and(|w| w.generator == Gen::Xess)
}

/// Gives the layer what the rows choose now: at the start (before the swap
/// chain is made, [`super::load`]) and after every change of either row.
pub(super) fn apply(s: &State, at_start: bool) {
    let Some(w) = wanted(s) else { return };
    if at_start {
        larp_gpu::xefg::ask_at_start(if w.generator == Gen::Xess && w.count > 0 { xess_multiplier(w.count, None) } else { 0 });
    }
    let p = plan(w, Chain::now());
    larp_gpu::dlssfg::ask_generator(p.layer.0.layer_number());
    larp_gpu::dlssfg::ask(p.layer.1);
    larp_gpu::xefg::set_paused(!p.xess_on);
}

/// When a change of option `o` to `pick` takes effect, for the two rows;
/// none for any other option.
pub(super) fn when(s: &State, o: usize, pick: Pick) -> Option<When> {
    let (g, n) = rows(s)?;
    if o != g && o != n {
        return None;
    }
    let p = plan(wanted_with(s, o, pick)?, Chain::now());
    let restart = if o == g { p.generator_restart } else { p.count_restart || p.generator_restart };
    Some(if restart { When::Start(XESS_REASON) } else { When::Now })
}

/// Whether option `o`, one of the two rows, waits for the next start as it stands.
pub(super) fn pending(s: &State, o: usize) -> bool {
    matches!(when(s, o, s.opts[o].wanted), Some(When::Start(_)))
}

fn describe(fg: Fg) -> String {
    if fg.count == 0 {
        return larp_core::i18n::text("menu.choice.off").to_owned();
    }
    format!("{} {}x", fg.generator.name(), fg.count + 1)
}

/// The two rows' status line: what runs now against what the next start
/// runs, or how frame generation stands.
pub(super) fn status(s: &State) -> String {
    let Some(w) = wanted(s) else { return String::new() };
    let chain = Chain::now();
    let p = plan(w, chain);
    let mut said = if p.generator_restart || p.count_restart {
        let now = if p.now.count == 0 && w.count > 0 {
            larp_core::i18n::text("status.fg_off_until_restart").to_owned()
        } else {
            describe(p.now)
        };
        larp_core::i18n::format("status.fg_now_next", &[&now, &describe(p.next)])
    } else if w.generator == Gen::Xess {
        match chain {
            Chain::Failed if w.count > 0 => {
                larp_core::i18n::format("status.xefg_failed", &[&larp_gpu::xefg::failed().unwrap_or_default()])
            }
            Chain::Made { .. } | Chain::Asked(_) if w.count > 0 => match larp_gpu::xefg::status() {
                Some((version, shown)) => larp_core::i18n::format("status.xefg_active", &[&version, &shown]),
                None => larp_core::i18n::text("status.xefg_waiting").to_owned(),
            },
            _ => String::new(),
        }
    } else {
        larp_gpu::dlssfg::status()
    };
    if w.generator == Gen::Xess && w.count > 0 && xess_multiplier(w.count, chain.most()) < w.count + 1 {
        let most = chain.most().unwrap_or(larp_gpu::xefg::MOST_MULTIPLIER);
        if !said.is_empty() {
            said.push(' ');
        }
        said.push_str(&larp_core::i18n::format("status.xefg_most", &[&most]));
    }
    said
}

/// Shown after a `frame_generation` value while XeSS is chosen and runs it
/// at a lower multiplier: "3x" becomes "3x · XeSS 2x".
pub(super) fn count_text(s: &State, o: usize, pick: Pick, text: String) -> String {
    let Some((_, n)) = rows(s) else { return text };
    if o != n {
        return text;
    }
    match wanted_with(s, o, pick) {
        Some(w) if w.generator == Gen::Xess && w.count > 0 => {
            let m = xess_multiplier(w.count, Chain::now().most());
            if m < w.count + 1 { format!("{text} · XeSS {m}x") } else { text }
        }
        _ => text,
    }
}

/// `LARP_XESS_FG` as it was read before XeSS was a choice of the frame
/// generator: 2 to 4 (`2x`...) fixes both rows to XeSS at that multiplier
/// for the run; off (`off`, `0`) leaves frame generation off where XeSS is
/// the generator chosen, and changes nothing else. Applied to the options
/// read from the file, the environment's own variables read too.
pub(super) fn xess_env(opts: &mut [Opt], value: Option<&str>) {
    let Some(text) = value.map(str::trim).filter(|t| !t.is_empty()) else { return };
    let number = if text.eq_ignore_ascii_case("off") { Some(0) } else { text.trim_end_matches(['x', 'X']).parse::<u32>().ok() };
    let at = |opts: &[Opt], t: Target| opts.iter().position(|o| o.def.target == t);
    let (Some(g), Some(n)) = (at(opts, Target::FrameGenerator), at(opts, Target::FrameGeneration)) else { return };
    match number {
        Some(m @ 2..=4) => {
            opts[g].env = Some((format!("xess ({XESS_VAR}={text})"), XESS));
            opts[g].env_var = Some(XESS_VAR);
            opts[n].env = Some((format!("{m}x"), f64::from(m - 1)));
            opts[n].env_var = Some(XESS_VAR);
        }
        Some(0) => {
            if Gen::of(chosen(&opts[g], opts[g].wanted)) == Gen::Xess {
                opts[n].env = Some(("off".to_owned(), 0.0));
                opts[n].env_var = Some(XESS_VAR);
            }
        }
        _ => tracing::warn!("settings: {XESS_VAR}={text} is not off or 2 to 4, not used"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const fn fg(generator: Gen, count: u32) -> Fg {
        Fg { generator, count }
    }

    const MADE_2X: Chain = Chain::Made { multiplier: 2, most: 2 };

    #[test]
    fn the_layers_generators_switch_at_once_on_our_swap_chain() {
        for generator in [Gen::Auto, Gen::Dlss, Gen::Fsr, Gen::Mvfg, Gen::Ditto] {
            for count in 0..=5 {
                let p = plan(fg(generator, count), Chain::Ours);
                assert_eq!(p.layer, (generator, count));
                assert_eq!(p.now, fg(generator, count));
                assert!(!p.xess_on && !p.generator_restart && !p.count_restart, "{generator:?} {count}");
            }
        }
    }

    #[test]
    fn a_switch_to_xess_waits_for_the_restart_with_frame_generation_off() {
        let p = plan(fg(Gen::Xess, 1), Chain::Ours);
        assert_eq!(p.layer.1, 0, "no layer generator while XeSS waits");
        assert!(!p.xess_on);
        assert_eq!(p.now.count, 0);
        assert_eq!(p.next, fg(Gen::Xess, 1));
        assert!(p.generator_restart);
        // XeSS with frame generation off needs no restart: nothing to make.
        let off = plan(fg(Gen::Xess, 0), Chain::Ours);
        assert!(!off.generator_restart && off.layer.1 == 0);
    }

    #[test]
    fn a_switch_away_from_running_xess_waits_for_the_restart_with_nothing_generating() {
        for generator in [Gen::Auto, Gen::Dlss, Gen::Fsr, Gen::Mvfg, Gen::Ditto] {
            let p = plan(fg(generator, 1), MADE_2X);
            assert!(p.generator_restart, "{generator:?}");
            assert!(!p.xess_on, "XeSS paused while {generator:?} waits");
            assert_eq!(p.layer.1, 0, "{generator:?} does not run beside Intel's swap chain");
            assert_eq!(p.next, fg(generator, 1));
            // Off either way: nothing waits for the restart.
            let off = plan(fg(generator, 0), MADE_2X);
            assert!(!off.generator_restart && !off.xess_on && off.layer.1 == 0, "{generator:?} off");
        }
    }

    #[test]
    fn running_xess_pauses_and_resumes_at_once_and_a_new_multiplier_waits() {
        let on = plan(fg(Gen::Xess, 1), MADE_2X);
        assert!(on.xess_on && !on.generator_restart && !on.count_restart);
        assert_eq!(on.now, fg(Gen::Xess, 1));
        let off = plan(fg(Gen::Xess, 0), MADE_2X);
        assert!(!off.xess_on && !off.generator_restart && !off.count_restart);
        // 3x on a card whose most is 2x: still 2x, nothing to restart for.
        let clamped = plan(fg(Gen::Xess, 2), MADE_2X);
        assert!(clamped.xess_on && !clamped.count_restart);
        assert_eq!(clamped.next, fg(Gen::Xess, 1));
        // A card offering 4x, made at 2x: 3x takes a restart, 2x runs on.
        let roomy = Chain::Made { multiplier: 2, most: 4 };
        let more = plan(fg(Gen::Xess, 2), roomy);
        assert!(more.xess_on && more.count_restart && !more.generator_restart);
        assert_eq!(more.now, fg(Gen::Xess, 1));
        assert_eq!(more.next, fg(Gen::Xess, 2));
    }

    #[test]
    fn never_two_generators_at_once() {
        let gens = [Gen::Auto, Gen::Dlss, Gen::Fsr, Gen::Mvfg, Gen::Ditto, Gen::Xess];
        let chains = [Chain::Ours, Chain::Asked(2), MADE_2X, Chain::Made { multiplier: 3, most: 4 }, Chain::Failed];
        for generator in gens {
            for count in 0..=5 {
                for chain in chains {
                    let p = plan(fg(generator, count), chain);
                    assert!(!(p.xess_on && p.layer.1 > 0), "{generator:?} {count} {chain:?}");
                    if chain.multiplier().is_some() {
                        assert_eq!(p.layer.1, 0, "the layer's generators stay off on Intel's swap chain");
                    }
                }
            }
        }
    }

    #[test]
    fn xess_that_failed_to_start_says_so_instead_of_waiting() {
        let p = plan(fg(Gen::Xess, 1), Chain::Failed);
        assert!(!p.generator_restart && !p.xess_on && p.layer.1 == 0);
        // Another generator works at once on the plain swap chain left.
        assert_eq!(plan(fg(Gen::Fsr, 1), Chain::Failed).layer, (Gen::Fsr, 1));
    }

    #[test]
    fn xess_runs_at_most_4x_and_what_the_card_offers() {
        assert_eq!(xess_multiplier(1, None), 2);
        assert_eq!(xess_multiplier(3, None), 4);
        assert_eq!(xess_multiplier(5, None), 4);
        assert_eq!(xess_multiplier(2, Some(2)), 2);
        assert_eq!(xess_multiplier(0, None), 2);
    }

    #[test]
    fn a_generator_from_its_value() {
        let s = larp_game::settings::SETTINGS.iter().find(|s| s.key == "frame_generator").unwrap();
        let gens: Vec<Gen> = s.choices.iter().map(|c| Gen::of(Some(c.value))).collect();
        assert_eq!(gens, [Gen::Dlss, Gen::Fsr, Gen::Mvfg, Gen::Ditto, Gen::Xess]);
        assert_eq!(Gen::of(None), Gen::Auto);
        assert_eq!(s.choices.iter().find(|c| c.text == "xess").map(|c| c.value), Some(XESS));
    }

    fn opts(generator: Pick, generation: Pick) -> Vec<Opt> {
        larp_game::settings::SETTINGS
            .iter()
            .filter(|d| matches!(d.target, Target::FrameGenerator | Target::FrameGeneration))
            .map(|def| {
                let pick = if def.target == Target::FrameGenerator { generator } else { generation };
                Opt { def, wanted: pick, running: pick, queued: None, title: None, env: None, env_var: None }
            })
            .collect()
    }

    fn env_of(opts: &[Opt], t: Target) -> Option<(f64, Option<&'static str>)> {
        opts.iter().find(|o| o.def.target == t).and_then(|o| o.env.as_ref().map(|e| (e.1, o.env_var)))
    }

    #[test]
    fn larp_xess_fg_still_asks_for_xess_at_its_multiplier() {
        for (text, count) in [("2", 1.0), ("2x", 1.0), ("3X", 2.0), (" 4x ", 3.0)] {
            let mut o = opts(Some(1), None);
            xess_env(&mut o, Some(text));
            assert_eq!(env_of(&o, Target::FrameGenerator), Some((XESS, Some(XESS_VAR))), "{text}");
            assert_eq!(env_of(&o, Target::FrameGeneration), Some((count, Some(XESS_VAR))), "{text}");
        }
    }

    #[test]
    fn larp_xess_fg_off_leaves_frame_generation_off_only_where_xess_is_chosen() {
        let mut fsr = opts(Some(1), Some(1));
        xess_env(&mut fsr, Some("off"));
        assert_eq!(env_of(&fsr, Target::FrameGeneration), None, "FSR 2x stays");
        let mut xess = opts(Some(4), Some(1));
        xess_env(&mut xess, Some("0"));
        assert_eq!(env_of(&xess, Target::FrameGeneration), Some((0.0, Some(XESS_VAR))));
        assert_eq!(env_of(&xess, Target::FrameGenerator), None);
    }

    #[test]
    fn larp_xess_fg_unset_or_unknown_changes_nothing() {
        for value in [None, Some(""), Some("5x"), Some("1"), Some("on")] {
            let mut o = opts(Some(1), Some(1));
            xess_env(&mut o, value);
            assert!(o.iter().all(|o| o.env.is_none()), "{value:?}");
        }
    }
}
