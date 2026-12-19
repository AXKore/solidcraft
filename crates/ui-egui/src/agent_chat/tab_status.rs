//! What each design tab's Assistant is doing, for the tab strip and the application bar's overview.
//!
//! Pure state: nothing here draws. A tab is `None` (no mark) while its Assistant is idle, so a
//! quiet strip stays quiet. [`AgentChat::unread_done`] is what makes a finished turn a
//! [`TabStatus::Done`] until the user looks.
use super::{AgentChat, State, shown};
use crate::SolveApp;
use crate::i18n::LocaleNames as _;

/// What a tab's Assistant shows ([`tab_status_for`] says which wins when several apply).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum TabStatus {
    /// This many requests wait for Allow or Deny.
    Waiting(usize),
    /// A turn runs (or the agent is starting).
    Working,
    /// The agent stopped, failed, or the turn was stopped or ended with an error.
    Error,
    /// The agent needs a sign-in.
    NeedsAuth,
    /// A turn ended normally and the user has not looked since.
    Done,
}

/// The status for these facts: Waiting, then Working, Error, NeedsAuth, Done; `None` for an idle
/// agent with nothing unseen. `failed`: the last turn ended with an error.
pub(crate) fn tab_status_for(state: State, waiting: usize, stopped: bool, failed: bool, unread_done: bool) -> Option<TabStatus> {
    if waiting > 0 {
        return Some(TabStatus::Waiting(waiting));
    }
    if matches!(state, State::Busy | State::Starting) {
        return Some(TabStatus::Working);
    }
    if matches!(state, State::Failed | State::Exited) || stopped || failed {
        return Some(TabStatus::Error);
    }
    if state == State::NeedsAuth {
        return Some(TabStatus::NeedsAuth);
    }
    unread_done.then_some(TabStatus::Done)
}

/// The status of `chat`'s tab. A turn that ended with an error keeps its task in `unfinished`
/// (`ended` is cleared once the turn's end is handled), so that counts as failed too.
pub(crate) fn tab_status(chat: &AgentChat) -> Option<TabStatus> {
    let failed = chat.ended.as_deref() == Some("error") || chat.unfinished.is_some();
    tab_status_for(chat.state(), chat.waiting(), chat.stopped, failed, chat.unread_done)
}

/// The conversations at work in, or belonging to, the tab at `index`. With one conversation shared
/// across tabs (`agent_shared_session`), Main is in the tab its turn works on while that tab is open,
/// else in the shown one. With separate conversations per tab, Main is in the shown tab and also in
/// any background linked tab its turn works on. A dedicated assistant is in its own tab, and also in
/// the linked design's tab its turn works on.
pub(crate) fn tab_chats(app: &SolveApp, index: usize) -> impl Iterator<Item = &AgentChat> {
    let docs = &app.docs;
    let shared = app.preferences.agent_shared_session;
    let at_work = move |chat: &AgentChat| chat.target_tab().and_then(|tab| docs.tab_index(tab)) == Some(index);
    let main = Some(super::main_chat(app)).filter(move |chat| {
        let pinned = shared && chat.target_tab().is_some_and(|tab| docs.tab_index(tab).is_some());
        if pinned { at_work(chat) } else { index == docs.active || at_work(chat) }
    });
    let shown_dedicated = if !docs.active_dedicated_chat {
        None
    } else if docs.viewing_dedicated {
        Some(&app.agent_chat)
    } else {
        docs.active_tab_dedicated_chat.as_deref()
    };
    let behind = (0..docs.count())
        .filter_map(move |i| docs.slot(i).map(|slot| (i, slot)))
        .filter(move |(_, slot)| !shared || slot.dedicated_chat)
        .map(|(i, slot)| (i, &slot.agent_chat));
    main.into_iter().chain(
        shown_dedicated
            .into_iter()
            .map(|chat| (docs.active, chat))
            .chain(behind)
            .filter(move |(i, chat)| *i == index || at_work(chat))
            .map(|(_, chat)| chat),
    )
}

/// The conversation whose status the tab at `index` shows and that status: the most urgent of
/// [`tab_chats`] that has one.
fn tab_winner(app: &SolveApp, index: usize) -> Option<(&AgentChat, TabStatus)> {
    tab_chats(app, index).filter_map(|chat| tab_status(chat).map(|status| (chat, status))).min_by_key(|(_, status)| urgency(Some(*status)))
}

/// The status of each open tab, indexed like the tabs: that of the most urgent Assistant there
/// ([`tab_chats`]). All `None` with the Assistant off.
pub(crate) fn tab_statuses(app: &SolveApp) -> Vec<Option<TabStatus>> {
    let count = app.docs.count();
    if !shown(app) {
        return vec![None; count];
    }
    (0..count).map(|index| tab_winner(app, index).map(|(_, status)| status)).collect()
}

/// One tab in the [`AssistantOverview`].
pub(crate) struct OverviewEntry {
    /// The tab's place among the tabs.
    pub index: usize,
    /// The design's name, as the tab shows it.
    pub title: String,
    /// The tab is the shown one.
    pub active: bool,
    pub status: Option<TabStatus>,
    /// What the Assistant is doing now, while it works.
    pub stage: Option<String>,
}

/// The Assistants of all tabs at a glance.
///
/// The counters count each distinct winning Assistant once, so one that marks both its own tab and
/// a linked tab it works in is not counted twice.
#[derive(Default)]
pub(crate) struct AssistantOverview {
    /// The tabs with a status, and the shown tab, most urgent first (Waiting, Working, Error, NeedsAuth,
    /// Done, then the shown tab when it has none), in tab order within a kind.
    pub entries: Vec<OverviewEntry>,
    /// Assistants whose turn runs (waiting ones are counted in `waiting_total`).
    pub busy_tabs: usize,
    /// Requests waiting for Allow or Deny, across all Assistants shown on tabs.
    pub waiting_total: usize,
    /// Assistants with a finished turn nobody has looked at.
    pub unread_done_tabs: usize,
    /// Assistants that stopped, failed, or ended their turn with an error.
    pub error_tabs: usize,
    /// Assistants that need a sign-in.
    pub needs_auth_tabs: usize,
    /// A tab other than the shown one is working, waiting, failed or finished: worth a look.
    pub background_active: bool,
}

/// How urgent a status is: smaller first.
fn urgency(status: Option<TabStatus>) -> u8 {
    match status {
        Some(TabStatus::Waiting(_)) => 0,
        Some(TabStatus::Working) => 1,
        Some(TabStatus::Error) => 2,
        Some(TabStatus::NeedsAuth) => 3,
        Some(TabStatus::Done) => 4,
        None => 5,
    }
}

pub(crate) fn assistant_overview(app: &SolveApp) -> AssistantOverview {
    let mut overview = AssistantOverview::default();
    if !shown(app) {
        return overview;
    }
    let locale = solidcraft_ui_text::Locale::for_language(&app.preferences.language);
    let mut counted: Vec<*const AgentChat> = Vec::new();
    for index in 0..app.docs.count() {
        let winner = tab_winner(app, index);
        let status = winner.map(|(_, status)| status);
        let active = index == app.docs.active;
        if status.is_none() && !active {
            continue;
        }
        let session = if active {
            &app.session
        } else if let Some(slot) = app.docs.slot(index) {
            &slot.session
        } else {
            continue;
        };
        if let Some((chat, status)) = winner {
            let chat_ptr = std::ptr::from_ref(chat);
            if !counted.iter().any(|&seen| std::ptr::eq(seen, chat_ptr)) {
                counted.push(chat_ptr);
                match status {
                    TabStatus::Waiting(n) => overview.waiting_total += n,
                    TabStatus::Working => overview.busy_tabs += 1,
                    TabStatus::Done => overview.unread_done_tabs += 1,
                    TabStatus::Error => overview.error_tabs += 1,
                    TabStatus::NeedsAuth => overview.needs_auth_tabs += 1,
                }
            }
        }
        if !active && matches!(status, Some(TabStatus::Waiting(_) | TabStatus::Working | TabStatus::Error | TabStatus::Done)) {
            overview.background_active = true;
        }
        overview.entries.push(OverviewEntry {
            index,
            // The name as the tab strip shows it, in every locale.
            title: locale.given_name(&crate::documents::tab_name(app, session)),
            active,
            status,
            stage: winner.and_then(|(chat, _)| chat.current_stage()).map(str::to_string),
        });
    }
    overview.entries.sort_by_key(|e| (urgency(e.status), e.index));
    overview
}

/// The status in words: the tab's tooltip names it, the overview lists it.
pub(crate) fn tab_status_text(status: TabStatus) -> String {
    match status {
        TabStatus::Waiting(count) => tr!("ui.assistant_tab_waiting", count = &count.to_string()),
        TabStatus::Working => tr!("ui.assistant_tab_working").to_string(),
        TabStatus::Error => tr!("ui.assistant_tab_error").to_string(),
        TabStatus::NeedsAuth => tr!("ui.assistant_tab_needs_auth").to_string(),
        TabStatus::Done => tr!("ui.assistant_tab_done").to_string(),
    }
}

/// A tab's tooltip line: "Assistant: Working…".
pub(crate) fn tab_status_tip(status: TabStatus) -> String {
    tr!("ui.assistant_tab_tip", status = &tab_status_text(status))
}

/// The overview's headline count: "2 Assistants working".
pub(crate) fn busy_text(count: usize) -> String {
    tr!("ui.assistant_overview_busy", count = &count.to_string())
}
