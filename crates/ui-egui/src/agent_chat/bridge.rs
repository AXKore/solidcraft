//! The Assistant bridge for an external harness (#23624, stage 3; #24085): `assistant.list`,
//! `assistant.read`, `assistant.send`, `assistant.stop`, `assistant.reset` and `assistant.wait` on
//! the control channel, which the MCP tools `assistant_list`, `assistant_read`, `assistant_send`,
//! `assistant_stop`, `assistant_reset` and `assistant_wait` call.
//!
//! A harness (Claude Code, a script) hands small local CAD work to the built-in Assistant of a
//! design tab and reads back what it did: the diff summaries of its turns, its failed tool calls
//! and the design's feature errors. It only ever acts as the person typing could:
//!
//! - The six methods are the desktop app's own: none is an engine command (so no plugin reaches
//!   them) and none is in the chat's gate (`gate::METHODS`), so the Assistant itself can never
//!   list, read, wait on, reset, prompt or stop an Assistant, its own or another tab's.
//! - Approvals stay in the window. There is no method to answer a question the Assistant asks, and
//!   a prompt sent here runs under the same mode and policy as one that was typed.
//! - A tab whose design file lies outside the folders the client may use (`vfs::check`) is not
//!   listed and is refused like a tab that does not exist, without naming it.
//! - A prompt goes into the conversation as a message of its own: the message box, its picks and
//!   the files on the next message are the person's, and stay as they are.
//! - Nothing here is published to the watchers of the design (`DocumentWatch`): the answers go to
//!   the one client that asked.

use std::sync::atomic::AtomicBool;
use std::sync::mpsc::Sender;
use std::sync::{Arc, Weak};
use std::time::Duration;

use serde_json::{Value, json};
use solidcraft_engine::Session;
use solidcraft_engine::io::vfs;

use super::backend::ToolStatus;
use super::context::Context as Chips;
use super::{
    AgentChat, Item, MAX_PENDING, MAX_PROMPT, Pending, State, acp, agents, cancel, cancel_on, configured_allow_paths, decline_all, decline_all_on,
    end_turn, end_turn_on, settings, shown, start_turn_with_on,
};
use crate::SolveApp;
use crate::control::{ControlRequest, ControlResponse};
use crate::control_params::{
    AssistantClose, AssistantOpen, AssistantRead, AssistantReset, AssistantSend, AssistantStop, AssistantSwitch, AssistantWait, ConversationParam,
    IdOrName,
};

type TurnToken = Arc<AtomicBool>;

/// Who invoked an `assistant.*` bridge method.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Caller {
    /// External MCP client or desktop harness (`chat_turn` is `None`).
    External,
    /// Shared Main in-app Assistant turn.
    Main,
    /// Tab-confined Dedicated in-app Assistant turn.
    Dedicated,
}

fn caller_of(app: &SolveApp, chat_turn: Option<&TurnToken>) -> Caller {
    let Some(turn) = chat_turn else { return Caller::External };
    if super::dedicated_owner_tab_for_turn(app, Some(turn)).is_some() { Caller::Dedicated } else { Caller::Main }
}

/// Execution-time caller enforcement for `assistant.*` methods.
fn require_caller(app: &SolveApp, chat_turn: Option<&TurnToken>, method: &str) -> Result<Caller, String> {
    let caller = caller_of(app, chat_turn);
    match caller {
        Caller::Dedicated => Err(super::dedicated_confinement_refusal(method)),
        Caller::Main if !app.preferences.agent_shared_session => Err(format!("`{method}` is not available in the agent chat")),
        other => Ok(other),
    }
}

/// Prevent the Main assistant from addressing itself (self-deadlock / self-stop / self-reset);
/// omitted `conversation` defaults to `Dedicated` for Main callers.
fn effective_conversation(caller: Caller, conversation: Option<ConversationParam>, method: &str) -> Result<Option<ConversationParam>, String> {
    if caller == Caller::Main {
        match conversation {
            Some(ConversationParam::Main) => Err(format!("{method}: the Main Assistant cannot address `conversation: \"main\"`")),
            None | Some(ConversationParam::Dedicated) => Ok(Some(ConversationParam::Dedicated)),
        }
    } else {
        Ok(conversation)
    }
}

fn require_caller_document<'a>(caller: Caller, document: Option<&'a IdOrName>, method: &str) -> Result<Option<&'a IdOrName>, String> {
    if caller == Caller::Main && document.is_none() {
        return Err(format!("{method}: the Main Assistant must name the target tab with `document` (see `assistant.list`)"));
    }
    Ok(document)
}

fn validate_model(raw: &str, method: &str) -> Result<String, String> {
    let model = raw.trim();
    if model.is_empty() || model.chars().any(char::is_whitespace) || !super::model_id_valid(model) {
        return Err(format!("{method}: `model` must be a non-empty model id without whitespace or control characters"));
    }
    Ok(model.to_string())
}

fn main_busy_on_tab(app: &SolveApp, tab_id: u64) -> bool {
    let main = super::main_chat(app);
    main.has_active_turn() && main.target_tab().unwrap_or_else(|| app.docs.current_tab()) == tab_id
}

fn req_belongs_to_turn_on_tab(app: &SolveApp, req: &ControlRequest, turn: &TurnToken, tab_id: u64) -> bool {
    req.chat_turn.as_ref().is_some_and(|t| Arc::ptr_eq(t, turn))
        && match crate::documents::resolve_request_tab(app, req) {
            Ok(crate::documents::RequestTab::Active) => tab_id == app.docs.current_tab(),
            Ok(crate::documents::RequestTab::Background(t)) => t == tab_id,
            Err(_) => false,
        }
}

fn main_has_command_work_on_tab(app: &SolveApp, tab_id: u64) -> bool {
    let Some(turn) = super::main_chat(app).active_turn() else {
        return false;
    };
    let queued_held =
        app.chat_jobs.held.iter().chain(&app.control_held).any(|req| req_belongs_to_turn_on_tab(app, req, &turn, tab_id));
    if queued_held {
        return true;
    }
    if tab_id == app.docs.current_tab() {
        app.chat_jobs.job.as_ref().is_some_and(|job| job.belongs_to_turn(&turn))
            || app.chat_jobs.answering.iter().any(|job| job.belongs_to_turn(&turn))
            || app.control_job.as_ref().is_some_and(|job| job.belongs_to_turn(&turn))
            || app.control_answering.iter().any(|job| job.belongs_to_turn(&turn))
    } else {
        app.docs.slot_for_tab(tab_id).is_some_and(|slot| slot.jobs.chat_jobs.has_turn_work(&turn))
    }
}

fn main_busy_for_caller(app: &SolveApp, caller: Caller, tab_id: u64) -> bool {
    match caller {
        Caller::Main => main_has_command_work_on_tab(app, tab_id),
        Caller::External | Caller::Dedicated => main_busy_on_tab(app, tab_id),
    }
}

fn set_dedicated_yielded(app: &mut SolveApp, tab: &Tab, yielded: bool) {
    if tab.active {
        app.docs.active_dedicated_yielded_to_main = yielded;
    } else if let Some(slot) = app.docs.slot_mut(tab.index) {
        slot.dedicated_yielded_to_main = yielded;
    }
}

fn dedicated_has_chat_work(app: &SolveApp, tab: &Tab, turn: Option<&TurnToken>) -> bool {
    if let Some(turn) = turn
        && (app.chat_jobs.has_turn_work(turn) || app.docs.background_slots().any(|s| s.jobs.chat_jobs.has_turn_work(turn)))
    {
        return true;
    }
    if !tab.dedicated_yielded_to_main {
        if tab.active {
            if !main_busy_on_tab(app, tab.tab_id) && app.chat_jobs.has_chat_work() {
                return true;
            }
        } else if app.docs.slot(tab.index).is_some_and(|s| s.jobs.chat_jobs.has_chat_work()) {
            return true;
        }
    }
    false
}

fn with_dedicated_and_prefs<T>(app: &mut SolveApp, tab: &Tab, f: impl FnOnce(&mut AgentChat, &mut crate::prefs::Prefs) -> T) -> Option<T> {
    if !app.preferences.agent_shared_session || !tab.dedicated_chat {
        return None;
    }
    let SolveApp { agent_chat, docs, preferences, .. } = app;
    if tab.active {
        let chat = if docs.viewing_dedicated { agent_chat } else { docs.active_tab_dedicated_chat.as_deref_mut()? };
        Some(f(chat, preferences))
    } else {
        let slot = docs.slot_mut(tab.index)?;
        if !slot.dedicated_chat {
            return None;
        }
        Some(f(&mut slot.agent_chat, preferences))
    }
}

/// Transcript items `assistant.read` returns when `limit` is left out.
const DEFAULT_READ_LIMIT: usize = 100;
/// Most transcript items one `assistant.read` returns.
const MAX_READ_LIMIT: usize = 500;
/// Most changes, failures and feature errors one `assistant.read` lists (the newest).
const MAX_LISTED: usize = 50;
/// Longest text of a message or a tool's output in an answer, in characters.
const MAX_TEXT: usize = 8_000;
/// Longest tool input or output in an answer, in characters.
const MAX_DETAIL: usize = 4_000;
/// Default wait duration for `assistant.wait`, in milliseconds.
const DEFAULT_WAIT_TIMEOUT_MS: u64 = 30_000;
/// Maximum wait duration for `assistant.wait`, in milliseconds.
const MAX_WAIT_TIMEOUT_MS: u64 = 120_000;
/// Maximum tabs one `assistant.wait` may watch at once.
const MAX_WAIT_DOCUMENTS: usize = 64;
/// Maximum concurrent `assistant.wait` requests held by the window.
const MAX_PENDING_WAITS: usize = 64;
/// Maximum repaint interval while at least one `assistant.wait` is pending.
const WAIT_POLL_INTERVAL: Duration = Duration::from_millis(250);

/// A design tab this client may use, as `assistant.list` names it.
struct Tab {
    /// Its place among the tabs.
    index: usize,
    /// It is the shown one.
    active: bool,
    tab_id: u64,
    document_id: String,
    title: String,
    path: Option<String>,
    dedicated_chat: bool,
    dedicated_yielded_to_main: bool,
}

/// The Assistant is on (Preferences → AI features) and this is the desktop app.
fn require_shown(app: &SolveApp) -> Result<(), String> {
    if shown(app) { Ok(()) } else { Err("the Assistant is turned off (Preferences → AI features), so `assistant.*` is not available".into()) }
}

/// The tabs this client may use, in order: one whose design file lies outside the folders its
/// request names (`vfs::check`) is left out, as if it were not open.
fn tabs(app: &mut SolveApp) -> Vec<Tab> {
    let from_file = app.preferences.names_from_file;
    let active = app.docs.active;
    let active_tab = app.docs.active_tab();
    let active_dedicated = app.docs.active_dedicated_chat;
    let active_yielded = app.docs.active_dedicated_yielded_to_main;
    (0..app.docs.count())
        .filter_map(|index| {
            let (session, tab_id, dedicated_chat, dedicated_yielded_to_main) = if index == active {
                (&app.session, active_tab, active_dedicated, active_dedicated && active_yielded)
            } else {
                let slot = app.docs.slot(index)?;
                (&slot.session, slot.tab, slot.dedicated_chat, slot.dedicated_chat && slot.dedicated_yielded_to_main)
            };
            if session.path.as_deref().is_some_and(|path| vfs::check(path).is_err()) {
                return None;
            }
            Some(Tab {
                index,
                active: index == active,
                tab_id,
                document_id: session.document_id.clone(),
                title: if from_file { session.save_as_name() } else { session.doc.name.clone() },
                path: session.path.clone(),
                dedicated_chat,
                dedicated_yielded_to_main,
            })
        })
        .collect()
}

/// The tab `document` names (its document id, tab id, path, then title; the first kind that
/// matches decides), or the shown one. A tab left out of `tabs` is never found, and the error says
/// no more than a tab that is not open would.
fn resolve<'a>(tabs: &'a [Tab], document: Option<&IdOrName>) -> Result<&'a Tab, String> {
    let Some(wanted) = document else {
        return tabs.iter().find(|t| t.active).ok_or_else(|| {
            "the shown design is not one this client may use, so there is no default Assistant tab: name one with `document` (see `assistant.list`)"
                .to_string()
        });
    };
    let key = wanted.key();
    let rules: [&dyn Fn(&Tab) -> bool; 4] =
        [&|t| t.document_id == key, &|t| t.tab_id.to_string() == key, &|t| t.path.as_deref() == Some(key.as_str()), &|t| t.title == key];
    for rule in rules {
        let hits: Vec<&Tab> = tabs.iter().filter(|t| rule(t)).collect();
        match hits.as_slice() {
            [] => {}
            [one] => return Ok(*one),
            many => {
                return Err(format!("`{}` names {} tabs: name one by its `document` id (see `assistant.list`)", clip(&key, 80), many.len()));
            }
        }
    }
    Err(format!("no Assistant tab matches `{}` (see `assistant.list` for the tabs this client may use)", clip(&key, 80)))
}

/// The tab id that currently holds the shared Assistant (`agent_shared_session`): while a shared
/// turn is running or active on a still-open `target_tab`, that tab owns the shared chat even if
/// another tab is shown; otherwise the shown tab holds it.
fn shared_owner_tab(app: &SolveApp, tabs: &[Tab]) -> Option<u64> {
    if !app.preferences.agent_shared_session {
        return None;
    }
    let main_chat =
        if app.docs.active_dedicated_chat && app.docs.viewing_dedicated { app.docs.shared_agent_chat.as_deref() } else { Some(&app.agent_chat) };
    if let Some(chat) = main_chat
        && let Some(target) = chat.target_tab()
        && (chat.state() == State::Busy || chat.has_active_turn())
        && app.docs.tab_index(target).is_some()
    {
        return Some(target);
    }
    tabs.iter().find(|t| t.active).map(|t| t.tab_id).or_else(|| Some(app.docs.current_tab()))
}

fn tab_owns_chat(tab: &Tab, shared_owner: Option<u64>) -> bool {
    tab.dedicated_chat || shared_owner.is_none_or(|owner| tab.tab_id == owner)
}

/// Enforce Main ownership in shared-session mode (`shared_owner_tab`): another tab's Main
/// conversation cannot be read or driven while another tab holds the shared session.
fn own_shared_main(tabs: &[Tab], tab: &Tab, shared_owner: Option<u64>, method: &str) -> Result<(), String> {
    if let Some(owner) = shared_owner
        && tab.tab_id != owner
    {
        let owner_is_shown = tabs.iter().any(|t| t.tab_id == owner && t.active);
        if !owner_is_shown {
            return Err(format!(
                "{method}: Keep one chat across design tabs is on, and the running Assistant turn belongs to another tab (see `assistant.list`); name that tab with `document` or wait for it to finish"
            ));
        }
        return Err(format!(
            "{method}: Keep one chat across design tabs is on, so the Assistant belongs to the shown tab only: show that tab first, or leave `document` out"
        ));
    }
    Ok(())
}

/// With the shared conversation (Preferences → Keep one chat across design tabs) only the tab
/// holding the shared Assistant (`shared_owner_tab`) or a tab with its own dedicated Assistant may
/// be read or driven: another tab's own conversation is empty and not theirs to read or start.
fn own_chat(tabs: &[Tab], tab: &Tab, shared_owner: Option<u64>, method: &str) -> Result<(), String> {
    if !tab.dedicated_chat {
        own_shared_main(tabs, tab, shared_owner, method)?;
    }
    Ok(())
}

/// Choose the exact conversation on `tab`, applying `conversation` when given and preserving
/// omitted-field routing when left out (#26674).
fn resolve_conversation(
    shared: bool,
    tabs: &[Tab],
    tab: &Tab,
    shared_owner: Option<u64>,
    conversation: Option<ConversationParam>,
    method: &str,
) -> Result<WaitConversation, String> {
    match conversation {
        None => {
            own_chat(tabs, tab, shared_owner, method)?;
            Ok(WaitConversation::for_tab(shared, tab))
        }
        Some(ConversationParam::Dedicated) => {
            if !shared || !tab.dedicated_chat {
                return Err(format!("{method}: tab `{}` has no dedicated assistant", clip(&tab.title, 80)));
            }
            Ok(WaitConversation::Dedicated)
        }
        Some(ConversationParam::Main) => {
            if !shared {
                if tab.dedicated_chat {
                    return Err(format!(
                        "{method}: tab `{}` has no main conversation while Keep one chat across design tabs is off",
                        clip(&tab.title, 80)
                    ));
                }
                return Ok(WaitConversation::PerTab);
            }
            own_shared_main(tabs, tab, shared_owner, method)?;
            Ok(WaitConversation::SharedMain)
        }
    }
}

/// Run `f` on the conversation and the design of `tab`, the shown one or a tab behind it (reading
/// the Main assistant for the background owner of a shared session when `use_shared_chat` is set).
fn with_chat<T>(app: &mut SolveApp, tab: &Tab, use_shared_chat: bool, f: impl FnOnce(&mut AgentChat, &mut Session) -> T) -> Option<T> {
    if tab.active {
        let chat = if app.docs.active_dedicated_chat && !app.docs.viewing_dedicated {
            app.docs.active_tab_dedicated_chat.as_deref_mut().unwrap_or(&mut app.agent_chat)
        } else {
            &mut app.agent_chat
        };
        Some(f(chat, &mut app.session))
    } else if use_shared_chat && !tab.dedicated_chat {
        if app.docs.active_dedicated_chat && app.docs.viewing_dedicated {
            let (slot, shared_chat) = app.docs.slot_and_shared_mut(tab.index);
            slot.map(|slot| f(shared_chat.unwrap_or(&mut slot.agent_chat), &mut slot.session))
        } else {
            let SolveApp { agent_chat, docs, .. } = app;
            docs.slot_mut(tab.index).map(|slot| f(agent_chat, &mut slot.session))
        }
    } else {
        app.docs.slot_mut(tab.index).map(|slot| f(&mut slot.agent_chat, &mut slot.session))
    }
}

/// Dispatch `f` to `target`: explicit `conversation` choices use [`with_wait_conversation`] (strictly
/// bound to the mode/chat they named), while omitted requests preserve [`with_chat`] routing even
/// if `agent_shared_session` changed before an open dedicated tab finished transitioning.
fn with_resolved_conversation<T>(
    app: &mut SolveApp,
    tab: &Tab,
    explicit: Option<ConversationParam>,
    target: WaitConversation,
    shared: bool,
    f: impl FnOnce(&mut AgentChat, &mut Session) -> T,
) -> Option<T> {
    if explicit.is_some() { with_wait_conversation(app, tab, target, f) } else { with_chat(app, tab, shared && !tab.dedicated_chat, f) }
}

fn gone() -> String {
    "the design tab was closed meanwhile".into()
}

fn put(out: &mut Value, key: &str, value: Value) {
    if let Some(o) = out.as_object_mut() {
        o.insert(key.into(), value);
    }
}

/// `text` cut to `max` characters, with an ellipsis when something was left out.
fn clip(text: &str, max: usize) -> String {
    if text.chars().count() <= max {
        return text.to_string();
    }
    let mut cut: String = text.chars().take(max).collect();
    cut.push('…');
    cut
}

/// `value` as it is, or as text cut to [`MAX_DETAIL`] characters when it is long.
fn bounded(value: &Value) -> Value {
    match serde_json::to_string(value) {
        Ok(text) if text.chars().count() > MAX_DETAIL => Value::String(clip(&text, MAX_DETAIL)),
        _ => value.clone(),
    }
}

fn model_entry_json(id: &str, name: &str, description: &str) -> Value {
    if description.is_empty() { json!({"id": id, "name": name}) } else { json!({"id": id, "name": name, "description": description}) }
}

fn live_chat_for_agent<'a>(app: &'a SolveApp, agent_id: &str, need_models: bool) -> Option<&'a AgentChat> {
    let matches = |c: &AgentChat| c.state().running() && c.running_id == agent_id && (!need_models || !c.models.is_empty());
    if matches(&app.agent_chat) {
        return Some(&app.agent_chat);
    }
    if let Some(c) = app.docs.shared_agent_chat.as_deref().filter(|c| matches(c)) {
        return Some(c);
    }
    if let Some(c) = app.docs.active_tab_dedicated_chat.as_deref().filter(|c| matches(c)) {
        return Some(c);
    }
    app.docs.background_slots().map(|s| &s.agent_chat).find(|c| matches(c))
}

fn agents_json(app: &SolveApp, entries: &[agents::Entry]) -> Vec<Value> {
    entries
        .iter()
        .map(|entry| {
            let mut models: Vec<(String, String, String)> = Vec::new();
            let mut push_model = |id: &str, name: &str, description: &str| {
                let trimmed = id.trim();
                if trimmed.is_empty() || models.iter().any(|(existing, _, _)| existing == trimmed) {
                    return;
                }
                let label = if name.trim().is_empty() { trimmed.to_owned() } else { name.trim().to_owned() };
                models.push((trimmed.to_owned(), label, description.to_owned()));
            };
            if let Some(live) = live_chat_for_agent(app, &entry.id, true) {
                for m in &live.models {
                    push_model(&m.id, &m.name, &m.description);
                }
            } else if let Some(cached) = app.preferences.agent_model_cache.get(&entry.id)
                && !cached.is_empty()
            {
                for m in cached {
                    push_model(&m.id, &m.name, &m.description);
                }
            } else if entry.kind.is_api()
                && !entry.base_url.is_empty()
                && let Some(cached) = app.agent_chat.models_cache.get(&entry.base_url)
            {
                for m in cached {
                    push_model(&m.id, &m.name, &m.description);
                }
            } else if let Some(listed) = settings::cached_endpoint_models(&app.agent_chat.settings, entry) {
                for m in listed {
                    push_model(&m.id, &m.name, &m.description);
                }
            }
            if !entry.model.trim().is_empty() {
                push_model(&entry.model, &entry.model, "");
            }
            if let Some(saved) = app.preferences.agent_models.get(&entry.id) {
                push_model(saved, saved, "");
            }
            if let Some(allowed) = app.preferences.agent_visible_models.get(&entry.id)
                && !allowed.is_empty()
            {
                models.retain(|(id, _, _)| allowed.iter().any(|a| a.trim() == id));
                for id in allowed {
                    push_model(id, id, "");
                }
            }
            let available = match entry.kind {
                agents::Kind::Acp => !entry.argv.is_empty() && entry.problem.is_none() && entry.login != "signed_out",
                agents::Kind::Api | agents::Kind::Anthropic => !entry.base_url.trim().is_empty(),
            };
            let default_model = app
                .preferences
                .agent_models
                .get(&entry.id)
                .filter(|m| !m.trim().is_empty())
                .cloned()
                .or_else(|| (!entry.model.trim().is_empty()).then(|| entry.model.clone()));
            let custom_models_accepted = live_chat_for_agent(app, &entry.id, false)
                .map_or_else(|| entry.kind.is_api() || !models.is_empty(), AgentChat::custom_models_accepted);
            let models_json: Vec<Value> = models.iter().map(|(id, name, desc)| model_entry_json(id, name, desc)).collect();
            json!({
                "id": entry.id,
                "name": entry.name,
                "kind": entry.kind.id(),
                "available": available,
                "default_model": default_model,
                "models": models_json,
                "custom_models_accepted": custom_models_accepted,
            })
        })
        .collect()
}

/// A tab and the state of its Assistant.
fn info(chat: &AgentChat, session: &mut Session, tab: &Tab, shared: bool, own: bool, entries: &[agents::Entry], default_agent: &str) -> Value {
    let state = if own { chat.state() } else { State::Off };
    let agent = if own {
        agents::pick_entry(entries, chat.agent_id.as_deref(), default_agent)
            .map(|e| e.id)
            .or_else(|| chat.agent_id.clone())
            .or_else(|| (!chat.running_id.is_empty()).then(|| chat.running_id.clone()))
    } else {
        None
    };
    let model = (own && !chat.model.is_empty()).then(|| chat.model.clone());
    let requested_model = if own { chat.requested_model.clone() } else { None };
    let models: Vec<Value> = if own { chat.models.iter().map(|m| model_entry_json(&m.id, &m.name, &m.description)).collect() } else { Vec::new() };
    let yielded = tab.dedicated_chat && tab.dedicated_yielded_to_main;
    let active_owner = if tab.dedicated_chat && !yielded { "dedicated" } else { "main" };
    let mut out = json!({
        "document": tab.document_id,
        "document_id": tab.document_id,
        "tab_id": tab.tab_id,
        "title": tab.title,
        "path": tab.path,
        "active": tab.active,
        "connected": own && chat.backend.is_some() && state.running(),
        "running": state == State::Busy,
        "state": state.id(),
        "queued": if own { chat.pending.len() + usize::from(chat.queued.is_some()) } else { 0 },
        "waiting_approvals_count": if own { chat.waiting() } else { 0 },
        "revision": session.design_revision(),
        "shared_session": shared,
        "dedicated_chat": tab.dedicated_chat,
        "dedicated_yielded_to_main": yielded,
        "active_owner": active_owner,
    });
    put(&mut out, "agent", json!(agent));
    put(&mut out, "model", json!(model));
    put(&mut out, "requested_model", json!(requested_model));
    put(&mut out, "models", json!(models));
    out
}

/// `assistant.list`: the tabs this client may use, each with the state of its Assistant, plus the
/// configured harnesses and discovered models (`agents`).
pub(crate) fn list(app: &mut SolveApp, chat_turn: Option<&TurnToken>) -> Result<Value, String> {
    require_shown(app)?;
    require_caller(app, chat_turn, "assistant.list")?;
    let shared = app.preferences.agent_shared_session;
    let entries = agents::entries(app);
    let default_agent = app.preferences.agent_default.clone();
    let agents_list = agents_json(app, &entries);
    let tabs = tabs(app);
    let shared_owner = shared_owner_tab(app, &tabs);
    let listed: Vec<Value> = tabs
        .iter()
        .filter_map(|tab| {
            let own = tab_owns_chat(tab, shared_owner);
            let use_shared = shared && own && !tab.dedicated_chat;
            with_chat(app, tab, use_shared, |chat, session| info(chat, session, tab, shared, own, &entries, &default_agent))
        })
        .collect();
    Ok(json!({"tabs": listed, "shared_session": shared, "agents": agents_list}))
}

fn status_name(status: Option<ToolStatus>) -> Value {
    match status {
        Some(ToolStatus::Pending) => json!("pending"),
        Some(ToolStatus::InProgress) => json!("in_progress"),
        Some(ToolStatus::Completed) => json!("completed"),
        Some(ToolStatus::Failed) => json!("failed"),
        None => Value::Null,
    }
}

/// One transcript item for a client: what it says, cut to a size that fits an answer.
fn item_json(index: u64, item: &Item) -> Value {
    match item {
        Item::User { text, files, .. } => json!({"index": index, "kind": "user", "text": clip(text, MAX_TEXT), "files": files}),
        Item::Agent { thought, text } => json!({"index": index, "kind": "agent", "thought": thought, "text": clip(text, MAX_TEXT)}),
        Item::Tool { id, title, kind, status, input, output } => json!({
            "index": index,
            "kind": "tool",
            "id": id,
            "title": clip(title, 200),
            "tool_kind": kind,
            "status": status_name(*status),
            "input": input.as_ref().map(bounded),
            "output": output.as_deref().map(|o| clip(o, MAX_DETAIL)),
        }),
        Item::Plan(steps) => {
            let steps: Vec<Value> = steps.iter().map(|(step, status)| json!({"step": clip(step, 300), "status": status})).collect();
            json!({"index": index, "kind": "plan", "steps": steps})
        }
        Item::Permission { title, answer, .. } => json!({"index": index, "kind": "permission", "title": clip(title, 300), "answer": answer}),
        Item::Approval { title, answer, .. } => json!({"index": index, "kind": "approval", "title": clip(title, 300), "answer": answer}),
        Item::Changes { steps, summary, features, undone, .. } => {
            json!({"index": index, "kind": "changes", "steps": steps, "summary": summary, "features": features, "undone": undone})
        }
        Item::Notice { text, error, .. } => json!({"index": index, "kind": "notice", "text": clip(text, MAX_TEXT), "error": error}),
    }
}

/// A question that still waits for the person: the Assistant's own (`permission`) or a request of
/// its tools that SolidCraft holds (`approval`). Listed to be seen, never to be answered.
fn waiting_json(index: u64, item: &Item) -> Option<Value> {
    match item {
        Item::Approval { id, title, answer: None, .. } => Some(json!({"index": index, "kind": "approval", "id": id, "title": clip(title, 300)})),
        Item::Permission { title, answer: None, .. } => Some(json!({"index": index, "kind": "permission", "title": clip(title, 300)})),
        _ => None,
    }
}

/// The command and the params a tool call was made with, when its input says (`engine.execute`'s
/// `command` and `params`); else the call's title and its whole input.
fn call_of(input: Option<&Value>, title: &str) -> (Value, Value) {
    let Some(input) = input else { return (json!(clip(title, 200)), Value::Null) };
    match input.get("command").or_else(|| input.get("id")).and_then(Value::as_str) {
        Some(command) => (json!(command), bounded(input.get("params").unwrap_or(&Value::Null))),
        None => (json!(clip(title, 200)), bounded(input)),
    }
}

/// A failed tool call or an error notice of the conversation, with the design as `assistant.read`
/// finds it (the revision is the design's now, not when the failure happened).
fn failure_json(index: u64, item: &Item, document_id: &str, revision: u64) -> Option<Value> {
    match item {
        Item::Tool { id, title, status: Some(ToolStatus::Failed), input, output, .. } => {
            let (command, params) = call_of(input.as_ref(), title);
            let error = output.as_deref().filter(|o| !o.trim().is_empty()).unwrap_or(title);
            Some(json!({
                "index": index,
                "source": "tool",
                "tool": id,
                "command": command,
                "params": params,
                "error": clip(error, MAX_DETAIL),
                "document_id": document_id,
                "revision": revision,
            }))
        }
        Item::Notice { text, error: true, .. } => Some(json!({
            "index": index,
            "source": "notice",
            "command": Value::Null,
            "params": Value::Null,
            "error": clip(text, MAX_DETAIL),
            "document_id": document_id,
            "revision": revision,
        })),
        _ => None,
    }
}

/// The newest [`MAX_LISTED`] of `all`.
fn newest(mut all: Vec<Value>) -> Vec<Value> {
    let extra = all.len().saturating_sub(MAX_LISTED);
    all.drain(..extra);
    all
}

/// The features of the design that failed to build now (`session.model.results`).
fn feature_errors(session: &Session) -> Vec<Value> {
    session
        .model
        .results
        .iter()
        .filter_map(|r| {
            let error = r.error.as_deref()?;
            Some(json!({
                "feature": r.id,
                "name": r.name,
                "error": clip(error, MAX_DETAIL),
                "error_code": serde_json::to_value(&r.error_code).unwrap_or(Value::Null),
                "warning": r.warning,
            }))
        })
        .take(MAX_LISTED)
        .collect()
}

/// Compact snapshot of a tab's document/model state for orchestrators (`assistant.read` /
/// `assistant.wait` with `include_model_summary: true`, or automatically when a waited turn
/// settles).
fn model_summary(session: &mut Session) -> Value {
    let document_revision = session.design_revision();
    let bodies_count = session.model.state().bodies.len();
    let features_count = session.doc.features.len();
    let failed_features: Vec<Value> = session
        .model
        .results
        .iter()
        .filter_map(|r| {
            let error = r.error.as_deref()?;
            Some(json!({
                "id": r.id,
                "name": r.name,
                "error": clip(error, MAX_DETAIL),
            }))
        })
        .take(MAX_LISTED)
        .collect();
    json!({
        "document_revision": document_revision,
        "bodies_count": bodies_count,
        "features_count": features_count,
        "failed_features": failed_features,
    })
}

/// Monotonic count of all transcript items seen in `chat`, including evicted ones.
fn chat_total(chat: &AgentChat) -> u64 {
    chat.evicted_items.saturating_add(chat.items.len() as u64)
}

/// Build the `assistant.read` snapshot for `tab`.
#[allow(clippy::too_many_arguments)]
fn read_snapshot(
    chat: &AgentChat,
    session: &mut Session,
    tab: &Tab,
    shared: bool,
    own: bool,
    entries: &[agents::Entry],
    default_agent: &str,
    since: Option<u64>,
    limit: usize,
    summary_only: bool,
    include_model_summary: bool,
) -> Value {
    let mut out = info(chat, session, tab, shared, own, entries, default_agent);
    // Keep `model` reserved for the CAD `model_summary` snapshot in `assistant.read`/`assistant.wait`.
    if let Some(o) = out.as_object_mut() {
        o.remove("model");
    }
    let first = chat.evicted_items;
    let total = chat_total(chat);
    let truncated = since.is_some_and(|s| s < first);
    let start_seq = since.map_or_else(|| total.saturating_sub(limit as u64).max(first), |s| s.clamp(first, total));
    let end_seq = start_seq.saturating_add(limit as u64).min(total);
    let from_seq = since.map_or(first, |s| s.clamp(first, total));
    let start = usize::try_from(start_seq - first).unwrap_or(chat.items.len());
    let end = usize::try_from(end_seq - first).unwrap_or(chat.items.len());
    let from = usize::try_from(from_seq - first).unwrap_or(chat.items.len());
    let seq = |offset: usize| first.saturating_add(offset as u64);
    let document_id = session.document_id.clone();
    let revision = session.design_revision();
    let items: Vec<Value> = if summary_only {
        let slice = &chat.items[start..end];
        let last_agent = slice.iter().rposition(|i| matches!(i, Item::Agent { thought: false, .. }));
        slice
            .iter()
            .enumerate()
            .filter(|(rel, item)| {
                Some(*rel) == last_agent
                    || matches!(item, Item::Notice { error: true, .. } | Item::Approval { answer: None, .. } | Item::Permission { answer: None, .. })
            })
            .map(|(rel, item)| item_json(seq(start + rel), item))
            .collect()
    } else {
        chat.items.iter().enumerate().skip(start).take(end - start).map(|(n, i)| item_json(seq(n), i)).collect()
    };
    let changes: Vec<Value> =
        chat.items.iter().enumerate().skip(from).filter(|(_, i)| matches!(i, Item::Changes { .. })).map(|(n, i)| item_json(seq(n), i)).collect();
    let waiting: Vec<Value> = chat.items.iter().enumerate().filter_map(|(n, i)| waiting_json(seq(n), i)).collect();
    let failures: Vec<Value> =
        chat.items.iter().enumerate().skip(from).filter_map(|(n, i)| failure_json(seq(n), i, &document_id, revision)).collect();
    put(&mut out, "total", json!(total));
    put(&mut out, "since", json!(start_seq));
    put(&mut out, "next", json!(end_seq));
    put(&mut out, "has_more", json!(end_seq < total));
    put(&mut out, "truncated", json!(truncated));
    if summary_only {
        put(&mut out, "summary_only", json!(true));
    }
    put(&mut out, "items", json!(items));
    put(&mut out, "changes", json!(newest(changes)));
    put(&mut out, "waiting_approvals", json!(waiting));
    put(&mut out, "failures", json!(newest(failures)));
    put(&mut out, "feature_errors", json!(feature_errors(session)));
    if include_model_summary {
        put(&mut out, "model", model_summary(session));
    }
    out
}

/// `assistant.read {document?, conversation?, since?, limit?, summary_only?, include_model_summary?}`:
/// the selected conversation's state, a page of its transcript (`items`, each with its `index`;
/// `next` is the `since` of the following page), the summaries of its turns' changes, what waits for
/// approval, its failed calls and error notices, and the design's current feature errors. `since`
/// also limits `changes` and `failures`.
pub(crate) fn read(app: &mut SolveApp, chat_turn: Option<&TurnToken>, q: AssistantRead) -> Result<Value, String> {
    require_shown(app)?;
    let caller = require_caller(app, chat_turn, "assistant.read")?;
    let conversation = effective_conversation(caller, q.conversation, "assistant.read")?;
    let shared = app.preferences.agent_shared_session;
    let entries = agents::entries(app);
    let default_agent = app.preferences.agent_default.clone();
    let tabs = tabs(app);
    let shared_owner = shared_owner_tab(app, &tabs);
    let tab = resolve(&tabs, q.document.as_ref())?;
    let target = resolve_conversation(shared, &tabs, tab, shared_owner, conversation, "assistant.read")?;
    let limit = q.limit.unwrap_or(DEFAULT_READ_LIMIT).clamp(1, MAX_READ_LIMIT);
    let since = q.since;
    let summary_only = q.summary_only;
    let include_model_summary = q.include_model_summary;
    with_resolved_conversation(app, tab, conversation, target, shared, |chat, session| {
        read_snapshot(chat, session, tab, shared, true, &entries, &default_agent, since, limit, summary_only, include_model_summary)
    })
    .ok_or_else(gone)
}

/// What sending a prompt to a conversation does next.
enum Plan {
    /// The Assistant is ready: its turn starts now.
    Start,
    /// It is working: the prompt waits in the queue, which goes as one message when the turn ends.
    Pending,
    /// It is starting: the prompt goes when it is ready.
    Hold,
    /// It is not running: it starts, and the prompt goes when it is ready.
    Connect,
}

fn plan(chat: &AgentChat) -> Result<Plan, String> {
    let waiting = || "another message already waits for the Assistant to start".to_string();
    match chat.state() {
        State::Busy if chat.pending.len() >= MAX_PENDING => Err(format!("the Assistant's queue is full ({MAX_PENDING} messages)")),
        State::Busy => Ok(Plan::Pending),
        State::Ready if !chat.pending.is_empty() => {
            Err("the person using SolidCraft left messages waiting in this Assistant: they send or clear them first".into())
        }
        State::Ready => Ok(Plan::Start),
        State::Starting | State::Off | State::Exited | State::Failed if chat.queued.is_some() => Err(waiting()),
        State::Starting => Ok(Plan::Hold),
        State::NeedsAuth => Err("the Assistant needs the person using SolidCraft to sign in first".into()),
        State::Off | State::Exited | State::Failed => Ok(Plan::Connect),
    }
}

/// Put `text` in the conversation as `plan` says, as the person's own message would go, but with
/// nothing of the message box: no picks, no selection, no files. The place of its item.
fn place(chat: &mut AgentChat, session: &Session, target_tab: Option<u64>, plan: &Plan, text: String) -> Option<usize> {
    if matches!(plan, Plan::Pending) {
        chat.pending.push(Pending { text, image: false, context: Chips::default(), files: Vec::new(), quotes: Vec::new() });
        return None;
    }
    chat.push(Item::User {
        text: text.clone(),
        image: false,
        pictures: Vec::new(),
        context: Chips::default(),
        files: Vec::new(),
        quotes: Vec::new(),
    });
    chat.chips_version += 1;
    let at = chat.items.len().checked_sub(1);
    if matches!(plan, Plan::Start) {
        start_turn_with_on(chat, session, target_tab, text, false, at, Vec::new(), None, None);
    } else {
        chat.queued = Some((text, false, at, Vec::new()));
    }
    at
}

/// Take the message at `at` out of the conversation, when it is still there.
fn drop_message(chat: &mut AgentChat, at: Option<usize>) {
    if let Some(at) = at
        && matches!(chat.items.get(at), Some(Item::User { .. }))
    {
        chat.remove_item(at);
        chat.chips_version += 1;
    }
}

/// The Assistant could not start: take the prompt back (nothing was sent) and say why, in the
/// words the conversation has for it.
fn retract_if_failed(chat: &mut AgentChat, at: Option<usize>) -> Result<(), String> {
    if chat.state() != State::Failed {
        return Ok(());
    }
    chat.queued = None;
    drop_message(chat, at);
    let why = chat
        .items
        .iter()
        .rev()
        .find_map(|i| match i {
            Item::Notice { text, error: true, .. } => Some(clip(text, 300)),
            _ => None,
        })
        .unwrap_or_default();
    Err(format!("the Assistant could not start, so nothing was sent: {why}"))
}

#[cfg(not(target_arch = "wasm32"))]
fn connect_active(app: &mut SolveApp, ctx: &egui::Context) {
    super::connect(app, ctx);
}

#[cfg(target_arch = "wasm32")]
fn connect_active(_app: &mut SolveApp, _ctx: &egui::Context) {}

#[cfg(not(target_arch = "wasm32"))]
fn connect_active_dedicated(app: &mut SolveApp, ctx: &egui::Context) {
    let entries = agents::entries(app);
    let SolveApp { docs, preferences, services, agent_chat, session, .. } = app;
    let Some(chat) = docs.active_tab_dedicated_chat.as_deref_mut() else { return };
    chat.disconnect_document(session, false);
    let entry = agents::pick_entry(&entries, chat.agent_id.as_deref(), &preferences.agent_default);
    let mut starter = agent_chat.control_starter.take();
    super::connect_on(chat, preferences, services, entry, starter.as_mut(), ctx);
    agent_chat.control_starter = starter;
}

#[cfg(target_arch = "wasm32")]
fn connect_active_dedicated(_app: &mut SolveApp, _ctx: &egui::Context) {}

#[cfg(not(target_arch = "wasm32"))]
fn connect_shared_main(app: &mut SolveApp, tab: &Tab, ctx: &egui::Context) {
    if app.docs.active_dedicated_chat && app.docs.viewing_dedicated {
        let entries = agents::entries(app);
        let SolveApp { docs, preferences, services, agent_chat, session, .. } = app;
        let mut starter = agent_chat.control_starter.take();
        if tab.active {
            if let Some(chat) = docs.shared_agent_chat.as_deref_mut() {
                chat.disconnect_document(session, false);
                let entry = agents::pick_entry(&entries, chat.agent_id.as_deref(), &preferences.agent_default);
                super::connect_on(chat, preferences, services, entry, starter.as_mut(), ctx);
            }
        } else {
            let (slot, shared_chat) = docs.slot_and_shared_mut(tab.index);
            if let (Some(slot), Some(chat)) = (slot, shared_chat) {
                chat.disconnect_document(&mut slot.session, false);
                let entry = agents::pick_entry(&entries, chat.agent_id.as_deref(), &preferences.agent_default);
                super::connect_on(chat, preferences, services, entry, starter.as_mut(), ctx);
            }
        }
        agent_chat.control_starter = starter;
    } else {
        connect_active(app, ctx);
    }
}

#[cfg(target_arch = "wasm32")]
fn connect_shared_main(_app: &mut SolveApp, _tab: &Tab, _ctx: &egui::Context) {}

/// Start the agent of a tab behind the shown one, as the shown tab's Connect does: the agent that
/// tab's conversation picked (else the default), on an endpoint of its own for its tools.
#[cfg(not(target_arch = "wasm32"))]
fn connect_background(app: &mut SolveApp, index: usize, ctx: &egui::Context) {
    let entries = agents::entries(app);
    let SolveApp { docs, preferences, services, agent_chat, .. } = app;
    let Some(slot) = docs.slot_mut(index) else { return };
    slot.agent_chat.disconnect_document(&mut slot.session, false);
    let entry = agents::pick_entry(&entries, slot.agent_chat.agent_id.as_deref(), &preferences.agent_default);
    // The window's starter makes the endpoint; a hidden tab's own conversation holds none.
    let mut starter = agent_chat.control_starter.take();
    super::connect_on(&mut slot.agent_chat, preferences, services, entry, starter.as_mut(), ctx);
    agent_chat.control_starter = starter;
}

#[cfg(target_arch = "wasm32")]
fn connect_background(_app: &mut SolveApp, _index: usize, _ctx: &egui::Context) {}

/// `assistant.send {prompt, document?, conversation?}`: send `prompt` to the selected conversation
/// on the tab: its turn starts now when ready, queues behind a running turn, and an Assistant that
/// is not running is started first. Refused while the person has messages waiting in it, while it
/// needs a sign-in, and for a non-owner tab when the shared conversation is addressed.
pub(crate) fn send(app: &mut SolveApp, ctx: &egui::Context, chat_turn: Option<&TurnToken>, q: AssistantSend) -> Result<Value, String> {
    require_shown(app)?;
    let caller = require_caller(app, chat_turn, "assistant.send")?;
    let conversation = effective_conversation(caller, q.conversation, "assistant.send")?;
    let document = require_caller_document(caller, q.document.as_ref(), "assistant.send")?;
    let prompt = q.prompt.trim().to_string();
    if prompt.is_empty() {
        return Err("assistant.send: `prompt` must be a non-empty string".into());
    }
    if prompt.chars().count() > MAX_PROMPT {
        return Err(format!("assistant.send: `prompt` is longer than {MAX_PROMPT} characters"));
    }
    let shared = app.preferences.agent_shared_session;
    let entries = agents::entries(app);
    let default_agent = app.preferences.agent_default.clone();
    let open = tabs(app);
    let shared_owner = shared_owner_tab(app, &open);
    let tab = resolve(&open, document)?;
    let target = resolve_conversation(shared, &open, tab, shared_owner, conversation, "assistant.send")?;
    let planned = with_resolved_conversation(app, tab, conversation, target, shared, |chat, _| plan(chat)).ok_or_else(gone)??;
    let was_yielded = target == WaitConversation::Dedicated && tab.dedicated_yielded_to_main;
    if was_yielded {
        if main_busy_for_caller(app, caller, tab.tab_id) {
            return Err("assistant.send: the Main Assistant is working on that tab: wait for it to finish (`assistant.wait`) or stop it first".into());
        }
        set_dedicated_yielded(app, tab, false);
    }
    let status = match planned {
        Plan::Start => "started",
        Plan::Pending => "queued",
        Plan::Hold => "waiting_for_agent",
        Plan::Connect => "connecting",
    };
    let connect = matches!(planned, Plan::Connect);
    let target_tab = (tab.active || target != WaitConversation::PerTab).then_some(tab.tab_id);
    super::sync_all_instructions(app);
    let at = with_resolved_conversation(app, tab, conversation, target, shared, |chat, session| place(chat, session, target_tab, &planned, prompt))
        .ok_or_else(gone)?;
    if connect {
        match target {
            WaitConversation::Dedicated if tab.active && app.docs.viewing_dedicated => connect_active(app, ctx),
            WaitConversation::Dedicated if tab.active => connect_active_dedicated(app, ctx),
            WaitConversation::Dedicated => connect_background(app, tab.index, ctx),
            WaitConversation::SharedMain => connect_shared_main(app, tab, ctx),
            WaitConversation::PerTab if tab.active => connect_active(app, ctx),
            WaitConversation::PerTab => connect_background(app, tab.index, ctx),
        }
        let failed_or_off = with_resolved_conversation(app, tab, conversation, target, shared, |chat, _| {
            retract_if_failed(chat, at).map(|()| chat.state() == State::Off)
        })
        .ok_or_else(gone)?;
        match failed_or_off {
            Err(err) => {
                if was_yielded {
                    set_dedicated_yielded(app, tab, true);
                }
                return Err(err);
            }
            Ok(true) if was_yielded => set_dedicated_yielded(app, tab, true),
            Ok(_) => {}
        }
    }
    let now = tabs(app);
    let tab_now = now.iter().find(|t| t.tab_id == tab.tab_id).ok_or_else(gone)?;
    let mut out = with_resolved_conversation(app, tab_now, conversation, target, shared, |chat, session| {
        info(chat, session, tab_now, shared, true, &entries, &default_agent)
    })
    .ok_or_else(gone)?;
    put(&mut out, "status", json!(status));
    Ok(out)
}

/// `assistant.stop {document?, conversation?}`: stop the turn the selected conversation is working
/// on, as Stop does (what waits for approval is declined; messages queued meanwhile stay queued). A
/// prompt still waiting for the agent to start is taken back.
pub(crate) fn stop(app: &mut SolveApp, chat_turn: Option<&TurnToken>, q: AssistantStop) -> Result<Value, String> {
    require_shown(app)?;
    let caller = require_caller(app, chat_turn, "assistant.stop")?;
    let conversation = effective_conversation(caller, q.conversation, "assistant.stop")?;
    let document = require_caller_document(caller, q.document.as_ref(), "assistant.stop")?;
    let shared = app.preferences.agent_shared_session;
    let entries = agents::entries(app);
    let default_agent = app.preferences.agent_default.clone();
    let tabs = tabs(app);
    let shared_owner = shared_owner_tab(app, &tabs);
    let tab = resolve(&tabs, document)?;
    let target = resolve_conversation(shared, &tabs, tab, shared_owner, conversation, "assistant.stop")?;
    let (stopping, dropped) = with_resolved_conversation(app, tab, conversation, target, shared, |chat, _| match chat.state() {
        State::Busy => (true, false),
        State::Starting if chat.queued.is_some() => {
            let at = chat.queued.take().and_then(|(_, _, at, _)| at);
            drop_message(chat, at);
            (false, true)
        }
        _ => (false, false),
    })
    .ok_or_else(gone)?;
    if stopping {
        let is_displayed = match target {
            WaitConversation::Dedicated => tab.active && app.docs.viewing_dedicated,
            WaitConversation::SharedMain => !(app.docs.active_dedicated_chat && app.docs.viewing_dedicated),
            WaitConversation::PerTab => tab.active && !app.docs.active_dedicated_chat,
        };
        if is_displayed {
            cancel(app);
        } else {
            with_resolved_conversation(app, tab, conversation, target, shared, |chat, _| cancel_on(chat)).ok_or_else(gone)?;
        }
    }
    let mut out = with_resolved_conversation(app, tab, conversation, target, shared, |chat, session| {
        info(chat, session, tab, shared, true, &entries, &default_agent)
    })
    .ok_or_else(gone)?;
    put(&mut out, "stopped", json!(stopping));
    put(&mut out, "dropped_queued", json!(dropped));
    Ok(out)
}

/// Resolve an agent profile by id or display name (exact id, case-insensitive id, exact name,
/// case-insensitive name), refusing unknown or ambiguous names with the available entries listed.
fn resolve_agent<'a>(entries: &'a [agents::Entry], wanted: &str, method: &str) -> Result<&'a agents::Entry, String> {
    let key = wanted.trim();
    if key.is_empty() {
        return Err(format!("{method}: `agent` must be a non-empty string"));
    }
    let rules: [&dyn Fn(&agents::Entry) -> bool; 4] =
        [&|e| e.id == key, &|e| e.id.eq_ignore_ascii_case(key), &|e| e.name == key, &|e| e.name.eq_ignore_ascii_case(key)];
    for rule in rules {
        let hits: Vec<&agents::Entry> = entries.iter().filter(|e| rule(e)).collect();
        match hits.as_slice() {
            [] => {}
            [one] => return Ok(*one),
            many => {
                let ids: Vec<&str> = many.iter().map(|e| e.id.as_str()).collect();
                return Err(format!("{method}: `{}` matches {} agents ({}): name one by id", clip(key, 80), many.len(), ids.join(", ")));
            }
        }
    }
    if entries.is_empty() {
        return Err(format!("{method}: unknown agent `{}`; no agents are configured", clip(key, 80)));
    }
    let available: Vec<String> = entries.iter().map(|e| if e.name == e.id { e.id.clone() } else { format!("{} ({})", e.id, e.name) }).collect();
    Err(format!("{method}: unknown agent `{}`; available: {}", clip(key, 80), available.join(", ")))
}

/// Clear conversation history and state on `chat` (leaving the person's unsent composer draft,
/// picks and attachments untouched) and either switch to `switch_agent` or start a fresh session
/// on the live backend.
fn clear_conversation(
    chat: &mut AgentChat,
    session: &mut Session,
    running: bool,
    allow_paths: &[std::path::PathBuf],
    instructions: &str,
    switch_agent: Option<String>,
    requested_model: Option<String>,
) {
    chat.confirm_new = false;
    #[cfg(not(target_arch = "wasm32"))]
    {
        chat.export_tools = None;
    }
    chat.items.clear();
    chat.evicted_items = 0;
    chat.model_changes_shown = None;
    chat.all_selected = false;
    chat.times.clear();
    chat.turn_warning = None;
    chat.gallery = None;
    chat.chips_version += 1;
    chat.pending.clear();
    chat.by_path.clear();
    chat.pending_edit = None;
    chat.queued = None;
    chat.last = None;
    chat.unfinished = None;
    chat.steering = false;
    chat.stopped = false;
    chat.ended = None;
    chat.seen = None;
    chat.seen_design = None;
    chat.discard_end |= running;
    chat.model_revert = None;
    #[cfg(not(target_arch = "wasm32"))]
    {
        chat.api_service_tier = None;
        if let Some(b) = chat.backend.as_mut() {
            b.set_service_tier(agents::ServiceTier::Default);
        }
    }
    if let Some(new_agent) = switch_agent {
        let different = chat.agent_id.as_deref() != Some(new_agent.as_str()) || (!chat.running_id.is_empty() && chat.running_id != new_agent);
        chat.agent_id = Some(new_agent);
        if let Some(model) = requested_model {
            chat.requested_model = Some(model);
        } else if different {
            chat.requested_model = None;
        }
        if different {
            chat.disconnect_document(session, false);
            return;
        }
    } else if let Some(model) = requested_model {
        chat.requested_model = Some(model);
    }
    if matches!(chat.state(), State::Ready | State::Busy) {
        chat.restore_mode = Some(chat.mode.clone()).filter(|m| !m.is_empty());
        chat.state = Some(State::Starting);
        if let Some(b) = chat.backend.as_mut() {
            b.set_instructions(instructions);
            chat.synced_instructions = Some(instructions.to_owned());
            b.set_allow_paths(allow_paths);
            b.new_session();
        }
    } else if chat.backend.is_none() && matches!(chat.state(), State::Failed | State::Exited) {
        chat.state = Some(State::Off);
    }
    chat.clear_config();
}

/// `assistant.reset {document?, conversation?, agent?, model?}` (#24085, #26674): stop any running turn
/// cleanly, clear the selected conversation to a fresh zero-context session (leaving the person's
/// unsent composer text, picks, attachments and the design geometry untouched), and optionally switch
/// its selected agent profile and/or requested model.
pub(crate) fn reset(app: &mut SolveApp, chat_turn: Option<&TurnToken>, q: AssistantReset) -> Result<Value, String> {
    require_shown(app)?;
    let caller = require_caller(app, chat_turn, "assistant.reset")?;
    let conversation = effective_conversation(caller, q.conversation, "assistant.reset")?;
    let document = require_caller_document(caller, q.document.as_ref(), "assistant.reset")?;
    let shared = app.preferences.agent_shared_session;
    let open = tabs(app);
    let shared_owner = shared_owner_tab(app, &open);
    let tab = resolve(&open, document)?;
    let target = resolve_conversation(shared, &open, tab, shared_owner, conversation, "assistant.reset")?;
    let entries = agents::entries(app);
    let switch_agent = match q.agent.as_deref() {
        Some(wanted) => Some(resolve_agent(&entries, wanted, "assistant.reset")?.id.clone()),
        None => None,
    };
    let requested_model = match q.model.as_deref() {
        Some(raw) => Some(validate_model(raw, "assistant.reset")?),
        None => None,
    };
    let allow_paths = configured_allow_paths(&app.preferences.agent_allowed_paths);
    let instructions = app.preferences.agent_instructions.clone();
    let default_agent = app.preferences.agent_default.clone();
    match (target, tab.active) {
        (WaitConversation::Dedicated, true) => {
            let active_viewing = app.docs.viewing_dedicated;
            let active_tab = app.docs.current_tab();
            let turn =
                if active_viewing { app.agent_chat.active_turn() } else { app.docs.active_tab_dedicated_chat.as_ref().and_then(|c| c.active_turn()) };
            if let Some(turn) = turn {
                app.chat_jobs.cancel_turn(&turn);
                for slot in app.docs.background_mut() {
                    slot.jobs.chat_jobs.cancel_turn(&turn);
                }
            }
            if active_viewing {
                let running = app.agent_chat.state() == State::Busy;
                if running {
                    cancel(app);
                }
                decline_all(app, "the chat was reset");
                end_turn(app);
                clear_conversation(&mut app.agent_chat, &mut app.session, running, &allow_paths, &instructions, switch_agent, requested_model);
            } else if let Some(mut chat) = app.docs.active_tab_dedicated_chat.take() {
                let running = chat.state() == State::Busy;
                if running {
                    cancel_on(&mut chat);
                }
                decline_all_on(&mut chat, "the chat was reset");
                let working_tab = chat.target_tab().filter(|t| *t != active_tab);
                if let Some(target_tab) = working_tab
                    && let Some(slot) = app.docs.slot_for_tab_mut(target_tab)
                {
                    end_turn_on(&mut chat, &mut slot.session);
                    clear_conversation(&mut chat, &mut slot.session, running, &allow_paths, &instructions, switch_agent, requested_model);
                    app.docs.active_tab_dedicated_chat = Some(chat);
                    crate::documents::release_background_forms_for_tab(app, target_tab);
                } else {
                    end_turn_on(&mut chat, &mut app.session);
                    clear_conversation(&mut chat, &mut app.session, running, &allow_paths, &instructions, switch_agent, requested_model);
                    app.docs.active_tab_dedicated_chat = Some(chat);
                }
            }
        }
        (WaitConversation::Dedicated, false) => {
            let active_tab = app.docs.current_tab();
            let Some(mut chat) = app.docs.slot_mut(tab.index).map(|s| std::mem::take(&mut s.agent_chat)) else { return Err(gone()) };
            let running = chat.state() == State::Busy;
            if let Some(turn) = chat.active_turn() {
                app.chat_jobs.cancel_turn(&turn);
                for slot in app.docs.background_mut() {
                    slot.jobs.chat_jobs.cancel_turn(&turn);
                }
            }
            if running {
                cancel_on(&mut chat);
            }
            decline_all_on(&mut chat, "the chat was reset");
            let working_tab = chat.target_tab().unwrap_or(tab.tab_id);
            if working_tab == active_tab {
                end_turn_on(&mut chat, &mut app.session);
                clear_conversation(&mut chat, &mut app.session, running, &allow_paths, &instructions, switch_agent, requested_model);
            } else if let Some(slot) = app.docs.slot_for_tab_mut(working_tab) {
                end_turn_on(&mut chat, &mut slot.session);
                clear_conversation(&mut chat, &mut slot.session, running, &allow_paths, &instructions, switch_agent, requested_model);
            } else if let Some(slot) = app.docs.slot_mut(tab.index) {
                end_turn_on(&mut chat, &mut slot.session);
                clear_conversation(&mut chat, &mut slot.session, running, &allow_paths, &instructions, switch_agent, requested_model);
            }
            if let Some(slot) = app.docs.slot_mut(tab.index) {
                slot.agent_chat = chat;
            }
            crate::documents::release_idle_background_forms(app);
        }
        (WaitConversation::SharedMain, _) | (WaitConversation::PerTab, true) => {
            let use_shared = target == WaitConversation::SharedMain;
            if use_shared && app.docs.active_dedicated_chat && app.docs.viewing_dedicated {
                let main_turn = app.docs.shared_agent_chat.as_ref().and_then(|c| c.active_turn());
                if let Some(turn) = main_turn.as_ref() {
                    app.chat_jobs.cancel_turn(turn);
                    for slot in app.docs.background_mut() {
                        slot.jobs.chat_jobs.cancel_turn(turn);
                    }
                }
                if tab.active {
                    let SolveApp { docs, session, .. } = app;
                    if let Some(chat) = docs.shared_agent_chat.as_deref_mut() {
                        let running = chat.state() == State::Busy;
                        if running {
                            cancel_on(chat);
                        }
                        decline_all_on(chat, "the chat was reset");
                        end_turn_on(chat, session);
                        clear_conversation(chat, session, running, &allow_paths, &instructions, switch_agent, requested_model);
                    }
                } else {
                    let (slot, shared_chat) = app.docs.slot_and_shared_mut(tab.index);
                    let Some(slot) = slot else { return Err(gone()) };
                    if let Some(chat) = shared_chat {
                        let running = chat.state() == State::Busy;
                        if running {
                            cancel_on(chat);
                        }
                        decline_all_on(chat, "the chat was reset");
                        end_turn_on(chat, &mut slot.session);
                        clear_conversation(chat, &mut slot.session, running, &allow_paths, &instructions, switch_agent, requested_model);
                    }
                }
            } else {
                let running = app.agent_chat.state() == State::Busy;
                let main_turn = app.agent_chat.active_turn();
                if running {
                    cancel(app);
                }
                decline_all(app, "the chat was reset");
                end_turn(app);
                if shared {
                    if let Some(turn) = main_turn.as_ref() {
                        app.chat_jobs.cancel_turn(turn);
                        for slot in app.docs.background_mut() {
                            slot.jobs.chat_jobs.cancel_turn(turn);
                        }
                    }
                } else {
                    app.chat_jobs.cancel_all();
                }
                if tab.active {
                    clear_conversation(&mut app.agent_chat, &mut app.session, running, &allow_paths, &instructions, switch_agent, requested_model);
                } else {
                    let SolveApp { agent_chat, docs, .. } = app;
                    let Some(slot) = docs.slot_mut(tab.index) else { return Err(gone()) };
                    clear_conversation(agent_chat, &mut slot.session, running, &allow_paths, &instructions, switch_agent, requested_model);
                }
            }
            if shared {
                crate::documents::release_idle_background_forms(app);
            }
        }
        (WaitConversation::PerTab, false) => {
            let Some(slot) = app.docs.slot_mut(tab.index) else { return Err(gone()) };
            let running = slot.agent_chat.state() == State::Busy;
            if running {
                cancel_on(&mut slot.agent_chat);
            }
            decline_all_on(&mut slot.agent_chat, "the chat was reset");
            end_turn_on(&mut slot.agent_chat, &mut slot.session);
            slot.jobs.chat_jobs.cancel_all();
            clear_conversation(&mut slot.agent_chat, &mut slot.session, running, &allow_paths, &instructions, switch_agent, requested_model);
            crate::documents::release_idle_background_forms(app);
        }
    }
    let effective_agent = with_resolved_conversation(app, tab, conversation, target, shared, |chat, _| {
        agents::pick_entry(&entries, chat.agent_id.as_deref(), &default_agent).map(|e| e.id).or_else(|| chat.agent_id.clone())
    })
    .flatten();
    let mut out = with_resolved_conversation(app, tab, conversation, target, shared, |chat, session| {
        info(chat, session, tab, shared, true, &entries, &default_agent)
    })
    .ok_or_else(gone)?;
    put(&mut out, "reset", json!(true));
    put(&mut out, "agent", json!(effective_agent));
    Ok(out)
}

/// Whether `chat` is actively running a turn or starting up without waiting on a person's approval.
fn is_running(chat: &AgentChat) -> bool {
    chat.waiting() == 0 && matches!(chat.state(), State::Busy | State::Starting)
}

/// `assistant.open {document?, agent?, model?}`: give the tab a dedicated assistant, as the panel's Dedicated
/// button does, but without showing it: the conversation the person looks at stays, and its agent
/// starts with the first `assistant.send`. A tab that has one keeps it (`opened: false`); when idle
/// with the same (or unspecified) agent and a new `model`, its requested model is updated.
pub(crate) fn open(app: &mut SolveApp, chat_turn: Option<&TurnToken>, q: AssistantOpen) -> Result<Value, String> {
    require_shown(app)?;
    let caller = require_caller(app, chat_turn, "assistant.open")?;
    let document = require_caller_document(caller, q.document.as_ref(), "assistant.open")?;
    if !app.preferences.agent_shared_session {
        return Err(
            "assistant.open: Keep one chat across design tabs is off, so every tab already has an Assistant of its own: use `assistant.send` \
                    with its `document`"
                .into(),
        );
    }
    let open = tabs(app);
    let tab = resolve(&open, document)?;
    let entries = agents::entries(app);
    let default_agent = app.preferences.agent_default.clone();
    let agent = match q.agent.as_deref() {
        Some(wanted) => Some(resolve_agent(&entries, wanted, "assistant.open")?.id.clone()),
        None => None,
    };
    let model = match q.model.as_deref() {
        Some(raw) => Some(validate_model(raw, "assistant.open")?),
        None => None,
    };
    let opened = !tab.dedicated_chat;
    if opened {
        if main_busy_for_caller(app, caller, tab.tab_id) {
            return Err("assistant.open: the Main Assistant is working on that tab: wait for it to finish (`assistant.wait`) or stop it first".into());
        }
        super::open_dedicated_behind(app, tab.tab_id, agent, model).map_err(|conflict| match conflict {
            super::DedicatedConflict::Inside(_) => {
                "assistant.open: that design is linked under a tab that has a dedicated assistant, which already works on it (see `dedicated_chat` in `assistant.list`)"
            }
            super::DedicatedConflict::Contains(_) => {
                "assistant.open: a design linked under that one already has a dedicated assistant (see `dedicated_chat` in `assistant.list`): close it first"
            }
        })?;
    } else {
        if let Some(agent) = agent
            && with_wait_conversation(app, tab, WaitConversation::Dedicated, |chat, _| chat.agent_id.as_ref() != Some(&agent)).ok_or_else(gone)?
        {
            return Err(
                "assistant.open: that tab has a dedicated assistant that runs another agent: switch it with `assistant.reset` and `agent`".into()
            );
        }
        if let Some(model) = model {
            let (busy, turn) = with_wait_conversation(app, tab, WaitConversation::Dedicated, |chat, _| {
                (matches!(chat.state(), State::Busy | State::Starting), chat.active_turn())
            })
            .ok_or_else(gone)?;
            if busy || dedicated_has_chat_work(app, tab, turn.as_ref()) {
                return Err(
                    "assistant.open: that tab's dedicated assistant is busy: wait for it to finish (`assistant.wait`) or stop it before changing `model`"
                        .into(),
                );
            }
            with_dedicated_and_prefs(app, tab, |chat, preferences| {
                if chat.backend.is_some() && chat.state() == State::Ready {
                    if chat.config_pending {
                        return Err("assistant.open: that tab's dedicated assistant is updating its configuration: try again once it finishes".into());
                    }
                    let listed = chat.models.iter().any(|m| m.id == model);
                    if !listed && !chat.custom_models_accepted() {
                        return Err(format!(
                            "assistant.open: model `{}` is not listed by that tab's dedicated assistant and it does not accept custom models",
                            clip(&model, 80)
                        ));
                    }
                    chat.requested_model = Some(model);
                    super::apply_saved_model_on(chat, preferences);
                } else {
                    chat.requested_model = Some(model);
                }
                Ok(())
            })
            .ok_or_else(gone)??;
        }
    }
    let shared = app.preferences.agent_shared_session;
    let now = tabs(app);
    let tab = now.iter().find(|t| t.tab_id == tab.tab_id).ok_or_else(gone)?;
    let mut out = with_wait_conversation(app, tab, WaitConversation::Dedicated, |chat, session| {
        info(chat, session, tab, shared, true, &entries, &default_agent)
    })
    .ok_or_else(gone)?;
    put(&mut out, "opened", json!(opened));
    Ok(out)
}

/// `assistant.switch {document?, conversation}`: yield or re-acquire write ownership of a tab that
/// has an open dedicated assistant without closing it or losing its history or backend.
pub(crate) fn switch(app: &mut SolveApp, chat_turn: Option<&TurnToken>, q: AssistantSwitch) -> Result<Value, String> {
    require_shown(app)?;
    let caller = require_caller(app, chat_turn, "assistant.switch")?;
    let document = require_caller_document(caller, q.document.as_ref(), "assistant.switch")?;
    if !app.preferences.agent_shared_session {
        return Err("assistant.switch: Keep one chat across design tabs is off, so every tab has only its own Assistant".into());
    }
    let entries = agents::entries(app);
    let default_agent = app.preferences.agent_default.clone();
    let open = tabs(app);
    let tab = resolve(&open, document)?;
    if !tab.dedicated_chat {
        return Err(format!("assistant.switch: tab `{}` has no dedicated assistant", clip(&tab.title, 80)));
    }
    match q.conversation {
        ConversationParam::Main => {
            let (blocked, turn) = with_wait_conversation(app, tab, WaitConversation::Dedicated, |chat, _| {
                let busy = matches!(chat.state(), State::Busy | State::Starting);
                let waiting = !chat.held.is_empty() || chat.waiting() > 0 || chat.queued.is_some() || !chat.pending.is_empty();
                (busy || waiting, chat.active_turn())
            })
            .ok_or_else(gone)?;
            if blocked || dedicated_has_chat_work(app, tab, turn.as_ref()) {
                return Err(
                    "assistant.switch: that tab's dedicated assistant is busy or has waiting approvals or queued messages: wait for it to finish (`assistant.wait`) or clear them before switching to `main`"
                        .into(),
                );
            }
            set_dedicated_yielded(app, tab, true);
            if tab.active && app.docs.viewing_dedicated {
                super::switch_chat_view(app, false);
            }
        }
        ConversationParam::Dedicated => {
            if main_busy_for_caller(app, caller, tab.tab_id) {
                return Err(
                    "assistant.switch: the Main Assistant is working on that tab: wait for it to finish (`assistant.wait`) or stop it first".into()
                );
            }
            set_dedicated_yielded(app, tab, false);
            if tab.active && !app.docs.viewing_dedicated {
                super::switch_chat_view(app, true);
            }
        }
    }
    let shared = app.preferences.agent_shared_session;
    let now = tabs(app);
    let tab = now.iter().find(|t| t.tab_id == tab.tab_id).ok_or_else(gone)?;
    let mut out = with_wait_conversation(app, tab, WaitConversation::Dedicated, |chat, session| {
        info(chat, session, tab, shared, true, &entries, &default_agent)
    })
    .ok_or_else(gone)?;
    put(&mut out, "switched", json!(true));
    Ok(out)
}

/// `assistant.close {document?}`: close the tab's dedicated assistant, stopping the turn it is on, so
/// its linked designs are Main's again. Its conversation goes; the design stays as it is. Refused
/// while a message, a draft or files wait in it.
pub(crate) fn close(app: &mut SolveApp, chat_turn: Option<&TurnToken>, q: AssistantClose) -> Result<Value, String> {
    require_shown(app)?;
    let caller = require_caller(app, chat_turn, "assistant.close")?;
    let document = require_caller_document(caller, q.document.as_ref(), "assistant.close")?;
    let open = tabs(app);
    let tab = resolve(&open, document)?;
    let mut stopped = false;
    if tab.dedicated_chat {
        let (waiting, running) = with_wait_conversation(app, tab, WaitConversation::Dedicated, |chat, _| {
            (
                !chat.pending.is_empty() || chat.queued.is_some() || !chat.input.trim().is_empty() || chat.files() > 0,
                matches!(chat.state(), State::Busy | State::Starting),
            )
        })
        .ok_or_else(gone)?;
        if waiting {
            return Err(
                "assistant.close: messages, a draft or files wait in that dedicated assistant: they are sent or cleared first (`assistant.reset` \
                        clears the queue, not the person's draft)"
                    .into(),
            );
        }
        stopped = running;
        if tab.active {
            super::close_dedicated_chat(app);
        } else {
            crate::documents::close_background_dedicated_chat(app, tab.tab_id);
        }
        crate::documents::release_idle_background_forms(app);
    }
    Ok(json!({
        "document": tab.document_id,
        "document_id": tab.document_id,
        "tab_id": tab.tab_id,
        "title": tab.title,
        "closed": tab.dedicated_chat,
        "stopped": stopped,
    }))
}

/// Which conversation an accepted `assistant.wait` is bound to so opening or closing a Dedicated
/// assistant on the same tab cannot swap the waited-on conversation underneath a pending wait.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum WaitConversation {
    SharedMain,
    Dedicated,
    PerTab,
}

impl WaitConversation {
    fn for_tab(shared: bool, tab: &Tab) -> Self {
        if tab.dedicated_chat {
            Self::Dedicated
        } else if shared {
            Self::SharedMain
        } else {
            Self::PerTab
        }
    }
}

/// Run `f` against the exact conversation identity bound when a wait was accepted; returns `None`
/// if that conversation no longer exists (e.g. Dedicated closed, or shared-session mode toggled).
fn with_wait_conversation<T>(
    app: &mut SolveApp,
    tab: &Tab,
    conversation: WaitConversation,
    f: impl FnOnce(&mut AgentChat, &mut Session) -> T,
) -> Option<T> {
    let shared = app.preferences.agent_shared_session;
    match conversation {
        WaitConversation::SharedMain => {
            if !shared {
                return None;
            }
            if tab.active {
                let SolveApp { agent_chat, docs, session, .. } = app;
                let main = if docs.active_dedicated_chat && docs.viewing_dedicated { docs.shared_agent_chat.as_deref_mut()? } else { agent_chat };
                Some(f(main, session))
            } else if app.docs.active_dedicated_chat && app.docs.viewing_dedicated {
                let (slot, shared_chat) = app.docs.slot_and_shared_mut(tab.index);
                Some(f(shared_chat?, &mut slot?.session))
            } else {
                let SolveApp { agent_chat, docs, .. } = app;
                let slot = docs.slot_mut(tab.index)?;
                Some(f(agent_chat, &mut slot.session))
            }
        }
        WaitConversation::Dedicated => {
            if !shared || !tab.dedicated_chat {
                return None;
            }
            if tab.active {
                let SolveApp { agent_chat, docs, session, .. } = app;
                let chat = if docs.viewing_dedicated { agent_chat } else { docs.active_tab_dedicated_chat.as_deref_mut()? };
                Some(f(chat, session))
            } else {
                let slot = app.docs.slot_mut(tab.index)?;
                if !slot.dedicated_chat {
                    return None;
                }
                Some(f(&mut slot.agent_chat, &mut slot.session))
            }
        }
        WaitConversation::PerTab => {
            if shared || tab.dedicated_chat {
                return None;
            }
            if tab.active {
                Some(f(&mut app.agent_chat, &mut app.session))
            } else {
                let slot = app.docs.slot_mut(tab.index)?;
                Some(f(&mut slot.agent_chat, &mut slot.session))
            }
        }
    }
}

/// What a deferred `assistant.wait` watches.
enum WaitTarget {
    Single { document_id: String, since: Option<u64>, limit: usize, summary_only: bool, include_model_summary: bool, conversation: WaitConversation },
    Many { targets: Vec<(String, WaitConversation)>, include_model_summary: bool },
}

/// An `assistant.wait` request waiting for an Assistant tab to settle, emit items past `since`,
/// ask for approval, close, or time out, without blocking the UI thread (#24085).
pub(crate) struct PendingWait {
    target: WaitTarget,
    deadline: web_time::Instant,
    scope: Option<vfs::PathScope>,
    reply: Sender<ControlResponse>,
    connection: Option<Weak<()>>,
    ticket: Arc<solidcraft_control::Ticket>,
}

/// Evaluate `target` right now. Returns `Some(result)` when the wait should complete (either
/// because a watched tab satisfied the wake condition or because `timed_out` is true).
fn eval_wait(app: &mut SolveApp, target: &WaitTarget, timed_out: bool) -> Option<Value> {
    let shared = app.preferences.agent_shared_session;
    let entries = agents::entries(app);
    let default_agent = app.preferences.agent_default.clone();
    let open = tabs(app);
    let shared_owner = shared_owner_tab(app, &open);
    match target {
        WaitTarget::Single { document_id, since, limit, summary_only, include_model_summary, conversation } => {
            let Some(tab) = open.iter().find(|t| t.document_id == *document_id) else {
                return Some(json!({
                    "timed_out": false,
                    "closed": true,
                    "document": document_id,
                    "document_id": document_id,
                }));
            };
            let closed_reply = || {
                json!({
                    "timed_out": false,
                    "closed": true,
                    "document": document_id,
                    "document_id": document_id,
                })
            };
            let own = match conversation {
                WaitConversation::SharedMain => shared_owner.is_none_or(|owner| tab.tab_id == owner),
                WaitConversation::Dedicated => tab.dedicated_chat,
                WaitConversation::PerTab => !shared && !tab.dedicated_chat,
            };
            let Some(result) = with_wait_conversation(app, tab, *conversation, |chat, session| {
                let running = is_running(chat);
                let has_new = since.is_some_and(|s| chat_total(chat) > s);
                let ready = !running || has_new;
                if !ready && !timed_out {
                    return None;
                }
                let snapshot_own = own || *conversation == WaitConversation::SharedMain || !running;
                let with_model = *include_model_summary || !running;
                let mut out =
                    read_snapshot(chat, session, tab, shared, snapshot_own, &entries, &default_agent, *since, *limit, *summary_only, with_model);
                put(&mut out, "timed_out", json!(timed_out && !ready));
                put(&mut out, "closed", json!(false));
                put(&mut out, "awaiting_approval", json!(snapshot_own && chat.waiting() > 0));
                Some(out)
            }) else {
                return Some(closed_reply());
            };
            result
        }
        WaitTarget::Many { targets, include_model_summary } => {
            let mut rows = Vec::with_capacity(targets.len());
            let mut any_ready = false;
            for (doc_id, conversation) in targets {
                if let Some(tab) = open.iter().find(|t| t.document_id == *doc_id) {
                    let own = match conversation {
                        WaitConversation::SharedMain => shared_owner.is_none_or(|owner| tab.tab_id == owner),
                        WaitConversation::Dedicated => tab.dedicated_chat,
                        WaitConversation::PerTab => !shared && !tab.dedicated_chat,
                    };
                    let entry = with_wait_conversation(app, tab, *conversation, |chat, session| {
                        let running = is_running(chat);
                        let snapshot_own = own || *conversation == WaitConversation::SharedMain;
                        let awaiting = snapshot_own && chat.waiting() > 0;
                        let mut row = info(chat, session, tab, shared, snapshot_own, &entries, &default_agent);
                        // Keep `model` reserved for the CAD `model_summary` snapshot in `assistant.read`/`assistant.wait`.
                        if let Some(o) = row.as_object_mut() {
                            o.remove("model");
                        }
                        put(&mut row, "closed", json!(false));
                        put(&mut row, "awaiting_approval", json!(awaiting));
                        if *include_model_summary {
                            put(&mut row, "model", model_summary(session));
                        }
                        (row, !running)
                    });
                    if let Some((row, ready)) = entry {
                        any_ready |= ready;
                        rows.push(row);
                    } else {
                        any_ready = true;
                        rows.push(json!({"document": doc_id, "document_id": doc_id, "closed": true}));
                    }
                } else {
                    any_ready = true;
                    rows.push(json!({"document": doc_id, "document_id": doc_id, "closed": true}));
                }
            }
            if !any_ready && !timed_out {
                return None;
            }
            Some(json!({
                "timed_out": timed_out && !any_ready,
                "shared_session": shared,
                "tabs": rows,
            }))
        }
    }
}

/// `assistant.wait {document?, documents?, conversation?, since?, timeout_ms?, limit?, summary_only?, include_model_summary?}`
/// (#24085, #26674): return at once (`Ok(Some(v))`) when the condition is already met or `timeout_ms` is
/// 0, else park the reply on `app.assistant_waits` (`Ok(None)`) to be completed on a later UI tick
/// without blocking egui.
pub(crate) fn wait(
    app: &mut SolveApp,
    ctx: &egui::Context,
    req: &ControlRequest,
    q: AssistantWait,
    scope: Option<vfs::PathScope>,
) -> Result<Option<Value>, String> {
    require_shown(app)?;
    let caller = require_caller(app, req.chat_turn.as_ref(), "assistant.wait")?;
    let conversation = effective_conversation(caller, q.conversation, "assistant.wait")?;
    let timeout_ms = q.timeout_ms.unwrap_or(DEFAULT_WAIT_TIMEOUT_MS);
    if timeout_ms > MAX_WAIT_TIMEOUT_MS {
        return Err(format!("assistant.wait: `timeout_ms` must be at most {MAX_WAIT_TIMEOUT_MS}"));
    }
    if q.document.is_some() && q.documents.is_some() {
        return Err("assistant.wait: give either `document` or `documents`, not both".into());
    }
    if q.documents.is_some() && q.since.is_some() {
        return Err("assistant.wait: `since` cannot be combined with `documents`".into());
    }
    let shared = app.preferences.agent_shared_session;
    let target = if let Some(docs) = q.documents {
        if docs.is_empty() || docs.len() > MAX_WAIT_DOCUMENTS {
            return Err(format!("assistant.wait: `documents` must contain 1 to {MAX_WAIT_DOCUMENTS} tabs"));
        }
        let open = tabs(app);
        let shared_owner = shared_owner_tab(app, &open);
        let mut targets: Vec<(String, WaitConversation)> = Vec::with_capacity(docs.len());
        for item in &docs {
            let tab = resolve(&open, Some(item))?;
            let conv = resolve_conversation(shared, &open, tab, shared_owner, conversation, "assistant.wait")?;
            if !targets.iter().any(|(id, _)| id == &tab.document_id) {
                targets.push((tab.document_id.clone(), conv));
            }
        }
        WaitTarget::Many { targets, include_model_summary: q.include_model_summary }
    } else {
        let open = tabs(app);
        let shared_owner = shared_owner_tab(app, &open);
        let tab = resolve(&open, q.document.as_ref())?;
        let conv = resolve_conversation(shared, &open, tab, shared_owner, conversation, "assistant.wait")?;
        let limit = q.limit.unwrap_or(DEFAULT_READ_LIMIT).clamp(1, MAX_READ_LIMIT);
        WaitTarget::Single {
            document_id: tab.document_id.clone(),
            since: q.since,
            limit,
            summary_only: q.summary_only,
            include_model_summary: q.include_model_summary,
            conversation: conv,
        }
    };
    if let Some(reply) = eval_wait(app, &target, timeout_ms == 0) {
        return Ok(Some(reply));
    }
    if app.assistant_waits.len() >= MAX_PENDING_WAITS {
        return Err(format!("assistant.wait: too many concurrent waits ({MAX_PENDING_WAITS})"));
    }
    let wait_duration = Duration::from_millis(timeout_ms);
    let deadline = web_time::Instant::now() + wait_duration;
    req.ticket.computing(false);
    let wake = ctx.clone();
    req.ticket.on_stop(move || wake.request_repaint());
    app.assistant_waits.push(PendingWait {
        target,
        deadline,
        scope,
        reply: req.reply.clone(),
        connection: req.connection.clone(),
        ticket: Arc::clone(&req.ticket),
    });
    ctx.request_repaint_after(wait_duration.min(WAIT_POLL_INTERVAL));
    Ok(None)
}

/// Check every parked `assistant.wait` request against the current tab states and deadlines.
pub(crate) fn poll_waits(app: &mut SolveApp, ctx: &egui::Context) {
    if app.assistant_waits.is_empty() {
        return;
    }
    poll_waits_at(app, ctx, web_time::Instant::now());
}

/// [`poll_waits`] at an explicit instant (tests advance the clock deterministically).
pub(crate) fn poll_waits_at(app: &mut SolveApp, ctx: &egui::Context, now: web_time::Instant) {
    if app.assistant_waits.is_empty() {
        return;
    }
    if let Err(error) = require_shown(app) {
        for wait in app.assistant_waits.drain(..) {
            if wait.ticket.back() {
                let _ = wait.reply.send(json!({"ok": false, "error": error}));
            }
        }
        return;
    }
    let pending = std::mem::take(&mut app.assistant_waits);
    let mut keep = Vec::with_capacity(pending.len());
    let mut soonest: Option<Duration> = None;
    for wait in pending {
        if wait.connection.as_ref().is_some_and(|c| c.strong_count() == 0) {
            wait.ticket.stop();
            continue;
        }
        if wait.ticket.is_cancelled() {
            let _ = wait.reply.send(crate::control_job::stopped_reply("`assistant.wait`", false));
            continue;
        }
        let timed_out = now >= wait.deadline;
        let ready = vfs::scoped(wait.scope.clone(), || eval_wait(app, &wait.target, timed_out));
        if let Some(result) = ready {
            if wait.ticket.back() {
                let _ = wait.reply.send(json!({"ok": true, "result": result}));
            } else {
                let _ = wait.reply.send(crate::control_job::stopped_reply("`assistant.wait`", false));
            }
            continue;
        }
        let left = wait.deadline.saturating_duration_since(now);
        soonest = Some(soonest.map_or(left, |s| s.min(left)));
        keep.push(wait);
    }
    app.assistant_waits = keep;
    if let Some(left) = soonest {
        ctx.request_repaint_after(left.min(WAIT_POLL_INTERVAL));
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;

    use super::super::Revision;
    use super::super::backend::{ChatBackend, Event, PromptPart};
    use super::*;

    /// A backend that records what the Assistant asks of it.
    #[derive(Clone, Default)]
    struct Probe {
        calls: Arc<Mutex<Vec<String>>>,
    }

    impl Probe {
        fn calls(&self) -> Vec<String> {
            self.calls.lock().map(|c| c.clone()).unwrap_or_default()
        }
        fn note(&self, call: String) {
            if let Ok(mut calls) = self.calls.lock() {
                calls.push(call);
            }
        }
    }

    impl ChatBackend for Probe {
        fn poll(&mut self) -> Vec<Event> {
            Vec::new()
        }
        fn prompt(&mut self, parts: &[PromptPart]) {
            let text = parts.iter().find_map(|p| if let PromptPart::Text(t) = p { Some(t.clone()) } else { None }).unwrap_or_default();
            self.note(format!("prompt: {text}"));
        }
        fn cancel(&mut self) {
            self.note("cancel".into());
        }
        fn new_session(&mut self) {
            self.note("new_session".into());
        }
        fn set_model(&mut self, model: &str) {
            self.note(format!("set_model: {model}"));
        }
        fn answer_permission(&mut self, _key: u64, _option: Option<&str>) {}
        fn authenticate(&mut self, _method: &str) {}
        fn shutdown(&mut self, _wait: bool) {}
    }

    // External-caller shims so existing bridge tests stay concise.
    fn list(app: &mut SolveApp) -> Result<Value, String> {
        super::list(app, None)
    }
    fn read(app: &mut SolveApp, q: AssistantRead) -> Result<Value, String> {
        super::read(app, None, q)
    }
    fn send(app: &mut SolveApp, ctx: &egui::Context, q: AssistantSend) -> Result<Value, String> {
        super::send(app, ctx, None, q)
    }
    fn stop(app: &mut SolveApp, q: AssistantStop) -> Result<Value, String> {
        super::stop(app, None, q)
    }
    fn reset(app: &mut SolveApp, q: AssistantReset) -> Result<Value, String> {
        super::reset(app, None, q)
    }
    fn open(app: &mut SolveApp, q: AssistantOpen) -> Result<Value, String> {
        super::open(app, None, q)
    }
    fn close(app: &mut SolveApp, q: AssistantClose) -> Result<Value, String> {
        super::close(app, None, q)
    }
    fn switch(app: &mut SolveApp, q: AssistantSwitch) -> Result<Value, String> {
        super::switch(app, None, q)
    }

    /// An app with the Assistant on, whose shown tab has a ready agent.
    fn fixture() -> (SolveApp, Probe, egui::Context) {
        let mut app = SolveApp::new(Session::default(), crate::Services::default());
        app.preferences.ai_features = true;
        app.preferences.agent_shared_session = false;
        app.preferences.names_from_file = false;
        let probe = Probe::default();
        app.agent_chat.backend = Some(Box::new(probe.clone()));
        app.agent_chat.state = Some(State::Ready);
        (app, probe, crate::fonts::test_context())
    }

    /// A tab behind the shown one (index 1) with a ready agent of its own.
    fn tab_behind(app: &mut SolveApp, title: &str, path: Option<&str>) -> Probe {
        let mut session = solidcraft_engine_app::session();
        session.doc_mut().name = title.into();
        session.path = path.map(str::to_string);
        crate::documents::open_tab_behind(app, session).expect("a tab opens behind");
        let probe = Probe::default();
        let slot = app.docs.slot_mut(1).expect("the tab is behind the shown one");
        slot.agent_chat.backend = Some(Box::new(probe.clone()));
        slot.agent_chat.state = Some(State::Ready);
        probe
    }

    fn behind(app: &mut SolveApp) -> &mut AgentChat {
        &mut app.docs.slot_mut(1).expect("the tab is behind the shown one").agent_chat
    }

    fn doc(name: &str) -> Option<IdOrName> {
        Some(IdOrName::Name(name.into()))
    }

    fn send_to(app: &mut SolveApp, ctx: &egui::Context, document: Option<IdOrName>, prompt: &str) -> Result<Value, String> {
        send(app, ctx, AssistantSend { prompt: prompt.into(), document, conversation: None })
    }

    fn read_of(app: &mut SolveApp, document: Option<IdOrName>) -> Value {
        read(app, AssistantRead { document, ..Default::default() }).expect("the tab reads")
    }

    fn scratch(name: &str) -> std::path::PathBuf {
        let dir = solidcraft_engine::io::vfs::temp_dir().join(format!("solidcraft-bridge-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("the scratch folder is made");
        dir
    }

    /// Every tab shows with its Assistant's state: the shown one and one behind it.
    #[test]
    fn list_names_every_tab_with_the_state_of_its_assistant() {
        let (mut app, _probe, _ctx) = fixture();
        app.session.doc_mut().name = "Shown".into();
        let _behind = tab_behind(&mut app, "Behind", None);
        behind(&mut app).pending.push(Pending {
            text: "later".into(),
            image: false,
            context: Chips::default(),
            files: Vec::new(),
            quotes: Vec::new(),
        });
        let listed = list(&mut app).expect("the tabs list");
        let tabs = listed["tabs"].as_array().expect("a list of tabs");
        assert_eq!(tabs.len(), 2, "{listed}");
        let (shown, hidden) = (&tabs[0], &tabs[1]);
        assert_eq!((shown["title"].as_str(), shown["active"].as_bool()), (Some("Shown"), Some(true)), "{shown}");
        assert_eq!((hidden["title"].as_str(), hidden["active"].as_bool()), (Some("Behind"), Some(false)), "{hidden}");
        for tab in tabs {
            for key in
                ["document", "tab_id", "title", "path", "connected", "running", "queued", "waiting_approvals_count", "revision", "shared_session"]
            {
                assert!(tab.get(key).is_some(), "{key} in {tab}");
            }
            assert_eq!(tab["connected"], true, "{tab}");
            assert_eq!(tab["running"], false, "{tab}");
        }
        assert_ne!(shown["document"], hidden["document"]);
        assert_ne!(shown["tab_id"], hidden["tab_id"]);
        assert_eq!((shown["queued"].as_u64(), hidden["queued"].as_u64()), (Some(0), Some(1)));
        assert_eq!(listed["shared_session"], false);
    }

    /// A tab whose design lies outside the client's folders is not listed, and is refused by
    /// read, send and stop as a tab that is not open, without its path in any answer.
    #[test]
    fn tabs_outside_the_clients_folders_are_hidden_and_refused_without_naming_them() {
        let root = scratch("scope");
        let (inside, outside) = (root.join("inside"), root.join("outside"));
        std::fs::create_dir_all(&inside).expect("a folder");
        std::fs::create_dir_all(&outside).expect("a folder");
        let (open, secret) = (inside.join("open-part.sc"), outside.join("secret-part.sc"));
        std::fs::write(&open, b"{}").expect("a file");
        std::fs::write(&secret, b"{}").expect("a file");
        let (mut app, _probe, ctx) = fixture();
        let _open = tab_behind(&mut app, "Open", Some(&open.to_string_lossy()));
        let hidden = tab_behind(&mut app, "Hidden", Some(&secret.to_string_lossy()));
        let scope = || Some(vfs::PathScope::new([inside.clone()]));

        let listed = vfs::scoped(scope(), || list(&mut app)).expect("the tabs list");
        let titles: Vec<&str> = listed["tabs"].as_array().expect("tabs").iter().filter_map(|t| t["title"].as_str()).collect();
        assert_eq!(titles.len(), 2, "{listed}");
        assert!(!titles.contains(&"Hidden") && titles.contains(&"Open"), "{listed}");
        assert!(!listed.to_string().contains("secret-part"), "{listed}");

        let secret_text = secret.to_string_lossy().into_owned();
        for name in ["Hidden", secret_text.as_str()] {
            let by = || doc(name);
            let refused = [
                vfs::scoped(scope(), || read(&mut app, AssistantRead { document: by(), ..Default::default() })),
                vfs::scoped(scope(), || send(&mut app, &ctx, AssistantSend { prompt: "hello".into(), document: by(), conversation: None })),
                vfs::scoped(scope(), || stop(&mut app, AssistantStop { document: by(), conversation: None })),
            ];
            for result in refused {
                let error = result.expect_err("a tab outside the folders is refused");
                assert!(error.contains("no Assistant tab matches"), "{error}");
                if name == "Hidden" {
                    assert!(!error.contains("secret-part"), "{error}");
                }
            }
        }
        // Nor by the id it has in the other list of tabs.
        let hidden_id = vfs::scoped(None, || list(&mut app)).expect("unconfined list")["tabs"][1]["document_id"].clone();
        let id = hidden_id.as_str().expect("an id").to_string();
        let error = vfs::scoped(scope(), || read(&mut app, AssistantRead { document: doc(&id), ..Default::default() })).expect_err("refused");
        assert!(!error.contains("secret-part") && !error.contains(&*outside.to_string_lossy()), "{error}");
        assert!(hidden.calls().is_empty(), "nothing was sent to the hidden tab: {:?}", hidden.calls());
        let _ = std::fs::remove_dir_all(&root);
    }

    /// With no `document`, the shown tab; when it is not one the client may use there is no default.
    #[test]
    fn a_shown_tab_outside_the_clients_folders_is_no_default() {
        let root = scratch("shown");
        let (inside, outside) = (root.join("inside"), root.join("outside"));
        std::fs::create_dir_all(&inside).expect("a folder");
        std::fs::create_dir_all(&outside).expect("a folder");
        let secret = outside.join("shown-secret.sc");
        std::fs::write(&secret, b"{}").expect("a file");
        let (mut app, _probe, ctx) = fixture();
        app.session.path = Some(secret.to_string_lossy().into_owned());
        let scope = Some(vfs::PathScope::new([inside]));
        vfs::scoped(scope, || {
            assert_eq!(list(&mut app).expect("lists")["tabs"].as_array().map(Vec::len), Some(0));
            let error = read(&mut app, AssistantRead::default()).expect_err("no default");
            assert!(error.contains("no default Assistant tab") && !error.contains("shown-secret"), "{error}");
            assert!(send_to(&mut app, &ctx, None, "hello").is_err());
            assert!(stop(&mut app, AssistantStop { document: None, conversation: None }).is_err());
        });
        let _ = std::fs::remove_dir_all(&root);
    }

    /// All four refuse cleanly with the Assistant off, and none changes anything.
    #[test]
    fn every_method_refuses_while_the_assistant_is_off() {
        let (mut app, probe, ctx) = fixture();
        app.preferences.ai_features = false;
        let off = |r: Result<Value, String>| r.expect_err("refused while the Assistant is off");
        for error in [
            off(list(&mut app)),
            off(read(&mut app, AssistantRead::default())),
            off(send_to(&mut app, &ctx, None, "hello")),
            off(stop(&mut app, AssistantStop { document: None, conversation: None })),
            off(reset(&mut app, AssistantReset { document: None, conversation: None, agent: None, model: None })),
            off(switch(&mut app, AssistantSwitch { document: None, conversation: ConversationParam::Main })),
        ] {
            assert!(error.contains("Assistant is turned off"), "{error}");
        }
        assert!(app.agent_chat.items.is_empty() && probe.calls().is_empty());
    }

    /// A prompt on the shown tab starts its turn and puts it in the conversation, while the
    /// message box, its picks and the files on the next message stay the person's.
    #[test]
    fn send_starts_a_turn_on_the_shown_tab_and_leaves_the_composer_alone() {
        let (mut app, probe, ctx) = fixture();
        app.agent_chat.input = "half a thought".into();
        app.agent_chat.pills.push(super::super::Pill { id: 1, label: "Face".into(), context: Chips::default() });
        app.agent_chat.add_file(super::super::attach::Attachment::imported("part.step".into()));
        app.agent_chat.attach_view = true;
        let reply = send_to(&mut app, &ctx, None, "  Fillet the top edges by 2 mm  ").expect("sent");
        assert_eq!(reply["status"], "started", "{reply}");
        assert_eq!(reply["running"], true, "{reply}");
        assert_eq!(probe.calls(), ["prompt: Fillet the top edges by 2 mm"]);
        assert!(matches!(app.agent_chat.items.last(), Some(Item::User { text, .. }) if text == "Fillet the top edges by 2 mm"));
        assert_eq!(app.agent_chat.state(), State::Busy);
        assert_eq!(app.agent_chat.input, "half a thought");
        assert_eq!(app.agent_chat.pills.len(), 1);
        assert_eq!(app.agent_chat.attachments.len(), 1);
        assert!(app.agent_chat.attach_view);
        assert!(app.agent_chat.pending.is_empty());
    }

    /// While a turn runs, a prompt queues behind it (and goes with what the person queued); while
    /// the agent starts it waits for it; one message already waiting for the start is not replaced.
    #[test]
    fn send_queues_behind_a_running_turn_and_a_starting_agent() {
        let (mut app, probe, ctx) = fixture();
        send_to(&mut app, &ctx, None, "first").expect("started");
        let queued = send_to(&mut app, &ctx, None, "second").expect("queued");
        assert_eq!((queued["status"].as_str(), queued["queued"].as_u64()), (Some("queued"), Some(1)), "{queued}");
        assert_eq!(probe.calls(), ["prompt: first"], "the second waits for the turn to end");
        assert!(matches!(app.agent_chat.pending.as_slice(), [Pending { text, .. }] if text == "second"));

        let (mut app, probe, ctx) = app_starting();
        let held = send_to(&mut app, &ctx, None, "when ready").expect("held");
        assert_eq!(held["status"], "waiting_for_agent", "{held}");
        assert!(probe.calls().is_empty());
        assert!(matches!(&app.agent_chat.queued, Some((text, ..)) if text == "when ready"));
        let error = send_to(&mut app, &ctx, None, "another").expect_err("one message waits already");
        assert!(error.contains("already waits"), "{error}");
        // Stop takes the waiting prompt back: nothing runs when the agent is ready.
        let stopped = stop(&mut app, AssistantStop { document: None, conversation: None }).expect("stopped");
        assert_eq!((stopped["stopped"].as_bool(), stopped["dropped_queued"].as_bool()), (Some(false), Some(true)), "{stopped}");
        assert!(app.agent_chat.queued.is_none() && app.agent_chat.items.is_empty());
    }

    fn app_starting() -> (SolveApp, Probe, egui::Context) {
        let (mut app, probe, ctx) = fixture();
        app.agent_chat.state = Some(State::Starting);
        (app, probe, ctx)
    }

    /// The person's own waiting messages (after Stop) and a pending sign-in are not sent over.
    #[test]
    fn send_does_not_mix_with_the_persons_waiting_messages_or_a_sign_in() {
        let (mut app, probe, ctx) = fixture();
        app.agent_chat.pending.push(Pending { text: "mine".into(), image: false, context: Chips::default(), files: Vec::new(), quotes: Vec::new() });
        let error = send_to(&mut app, &ctx, None, "harness").expect_err("refused");
        assert!(error.contains("left messages waiting"), "{error}");
        assert_eq!(app.agent_chat.pending.len(), 1);
        app.agent_chat.pending.clear();
        app.agent_chat.state = Some(State::NeedsAuth);
        assert!(send_to(&mut app, &ctx, None, "harness").expect_err("refused").contains("sign in"));
        assert!(probe.calls().is_empty() && app.agent_chat.items.is_empty());
    }

    /// A tab behind the shown one has an Assistant of its own: the prompt starts its turn there,
    /// and the shown tab's conversation, composer and design are not touched.
    #[test]
    fn send_to_a_background_tab_starts_its_own_turn() {
        let (mut app, shown, ctx) = fixture();
        app.agent_chat.input = "typing here".into();
        let hidden = tab_behind(&mut app, "Behind", None);
        let reply = send_to(&mut app, &ctx, doc("Behind"), "Add a 5 mm hole").expect("sent");
        assert_eq!(
            (reply["status"].as_str(), reply["active"].as_bool(), reply["running"].as_bool()),
            (Some("started"), Some(false), Some(true)),
            "{reply}"
        );
        assert_eq!(hidden.calls(), ["prompt: Add a 5 mm hole"]);
        assert!(shown.calls().is_empty() && app.agent_chat.items.is_empty());
        assert_eq!(app.agent_chat.input, "typing here");
        assert!(matches!(behind(&mut app).items.last(), Some(Item::User { text, .. }) if text == "Add a 5 mm hole"));
        let queued = send_to(&mut app, &ctx, doc("Behind"), "and a second one").expect("queued behind the turn");
        assert_eq!(queued["status"], "queued", "{queued}");
        // By id too, and the id the list gave.
        let listed = list(&mut app).expect("lists");
        let id = listed["tabs"][1]["document"].as_str().expect("an id").to_string();
        assert_eq!(read_of(&mut app, doc(&id))["title"], "Behind");
    }

    /// A tab behind the shown one whose Assistant is not running is started, as Connect starts it;
    /// when it cannot start, the prompt is taken back and the reason is the error.
    #[test]
    fn send_to_a_background_tab_connects_it_or_says_why_not() {
        let (mut app, _shown, ctx) = fixture();
        let _hidden = tab_behind(&mut app, "Behind", None);
        {
            let chat = behind(&mut app);
            chat.backend = None;
            chat.state = None;
        }
        // No agent is installed or configured in a test: the start fails, with the chat's own words.
        let error = send_to(&mut app, &ctx, doc("Behind"), "Make it taller").expect_err("cannot start");
        assert!(error.contains("could not start") && error.contains("nothing was sent"), "{error}");
        let chat = behind(&mut app);
        assert_eq!(chat.state(), State::Failed, "a start was tried on the tab behind");
        assert!(chat.queued.is_none(), "the prompt was taken back");
        assert!(!chat.items.iter().any(|i| matches!(i, Item::User { .. })), "no message is left in the conversation");
        assert!(chat.items.iter().any(|i| matches!(i, Item::Notice { error: true, .. })), "the reason stays in the conversation");
    }

    /// With the shared conversation only the shown tab has an Assistant: the others are refused.
    #[test]
    fn a_shared_conversation_is_only_the_shown_tabs() {
        let (mut app, probe, ctx) = fixture();
        app.preferences.agent_shared_session = true;
        let hidden = tab_behind(&mut app, "Behind", None);
        let listed = list(&mut app).expect("lists");
        assert_eq!(listed["shared_session"], true);
        assert_eq!(listed["tabs"][1]["connected"], false, "{listed}");
        for error in [
            send_to(&mut app, &ctx, doc("Behind"), "hello").expect_err("refused"),
            read(&mut app, AssistantRead { document: doc("Behind"), ..Default::default() }).expect_err("refused"),
            stop(&mut app, AssistantStop { document: doc("Behind"), conversation: None }).expect_err("refused"),
            reset(&mut app, AssistantReset { document: doc("Behind"), conversation: None, agent: None, model: None }).expect_err("refused"),
        ] {
            assert!(error.contains("Keep one chat across design tabs"), "{error}");
        }
        assert!(hidden.calls().is_empty() && behind(&mut app).items.is_empty());
        // The shown tab's is still reachable.
        assert_eq!(send_to(&mut app, &ctx, None, "hello").expect("sent")["status"], "started");
        assert_eq!(probe.calls(), ["prompt: hello"]);
    }

    #[test]
    fn shared_running_turn_stays_listed_and_readable_on_its_target_tab_after_tab_switch() {
        let (mut app, probe, ctx) = fixture();
        app.preferences.agent_shared_session = true;
        app.session.doc_mut().name = "WorkTab".into();
        let _third = tab_behind(&mut app, "ThirdTab", None);
        let _other = tab_behind(&mut app, "OtherTab", None);
        app.run("solid.box", json!({"length": 10, "width": 10, "height": 10})).expect("work box");
        let work_doc_id = app.session.document_id.clone();
        let work_rev = app.session.design_revision();

        let started = send_to(&mut app, &ctx, None, "work").expect("turn starts on WorkTab");
        assert_eq!(started["status"], "started");
        assert_eq!(app.agent_chat.target_tab(), Some(app.docs.current_tab()));

        crate::documents::switch(&mut app, 1);
        assert_eq!(app.session.doc.name, "OtherTab");

        let listed = list(&mut app).expect("lists after switch");
        let tabs = listed["tabs"].as_array().expect("tabs");
        assert_eq!(tabs.len(), 3);
        let work_row = &tabs[0];
        let other_row = &tabs[1];
        let third_row = &tabs[2];
        assert_eq!(work_row["title"], "WorkTab", "{work_row}");
        assert_eq!(work_row["active"], false, "{work_row}");
        assert_eq!(work_row["running"], true, "{work_row}");
        assert_eq!(work_row["state"], "busy", "{work_row}");
        assert_eq!(work_row["connected"], true, "{work_row}");
        assert_eq!(work_row["revision"], work_rev, "{work_row}");
        assert_eq!(other_row["title"], "OtherTab", "{other_row}");
        assert_eq!(other_row["active"], true, "{other_row}");
        assert_eq!(other_row["running"], false, "{other_row}");
        assert_eq!(other_row["state"], "off", "{other_row}");
        assert_eq!(other_row["connected"], false, "{other_row}");
        assert_eq!(third_row["title"], "ThirdTab", "{third_row}");
        assert_eq!(third_row["active"], false, "{third_row}");
        assert_eq!(third_row["running"], false, "{third_row}");
        assert_eq!(third_row["state"], "off", "{third_row}");
        assert_eq!(third_row["connected"], false, "{third_row}");

        let snapshot = read_of(&mut app, doc("WorkTab"));
        assert_eq!(snapshot["document_id"], work_doc_id);
        assert_eq!(snapshot["running"], true);
        assert_eq!(snapshot["revision"], work_rev);
        assert!(snapshot["items"].as_array().is_some_and(|items| items.iter().any(|i| i["text"] == "work")));

        for target in [None, doc("OtherTab"), doc("ThirdTab")] {
            let err = read(&mut app, AssistantRead { document: target, ..Default::default() }).expect_err("wrong tab refused");
            assert!(err.contains("belongs to another tab") && err.contains("assistant.list") && !err.contains("leave `document` out"), "{err}");
        }
        for err in [
            send_to(&mut app, &ctx, doc("ThirdTab"), "hi").expect_err("third tab send refused"),
            stop(&mut app, AssistantStop { document: doc("ThirdTab"), conversation: None }).expect_err("third tab stop refused"),
            reset(&mut app, AssistantReset { document: doc("ThirdTab"), conversation: None, agent: None, model: None })
                .expect_err("third tab reset refused"),
            wait_req(&mut app, &ctx, AssistantWait { document: doc("ThirdTab"), ..empty_wait() }).0.expect_err("third tab wait refused"),
        ] {
            assert!(err.contains("belongs to another tab") && err.contains("assistant.list") && !err.contains("leave `document` out"), "{err}");
        }

        assert!(
            eval_wait(
                &mut app,
                &WaitTarget::Single {
                    document_id: work_doc_id.clone(),
                    since: None,
                    limit: DEFAULT_READ_LIMIT,
                    summary_only: false,
                    include_model_summary: false,
                    conversation: WaitConversation::SharedMain,
                },
                false,
            )
            .is_none(),
            "single wait on running target tab must keep waiting"
        );
        assert!(
            eval_wait(
                &mut app,
                &WaitTarget::Many { targets: vec![(work_doc_id.clone(), WaitConversation::SharedMain)], include_model_summary: false },
                false,
            )
            .is_none(),
            "multi-tab wait including running target tab must keep waiting"
        );

        let (wait_res, wait_rx) = wait_req(&mut app, &ctx, AssistantWait { document: doc("WorkTab"), ..empty_wait() });
        assert!(wait_res.expect("wait on running owner accepted").is_none());

        let stopped = stop(&mut app, AssistantStop { document: doc("WorkTab"), conversation: None }).expect("stop targets WorkTab");
        assert_eq!(stopped["stopped"], true, "{stopped}");
        assert_eq!(probe.calls(), ["prompt: work", "cancel"]);

        app.agent_chat.push(Item::Agent { thought: false, text: "Final reply on WorkTab".into() });
        app.agent_chat.push(Item::Changes {
            steps: 1,
            summary: vec!["+ Box1".into()],
            features: vec![1],
            revision: Revision::of(&Arc::new(1u8)),
            history: Revision::of(&Arc::new(2u8)),
            undone: false,
        });
        end_turn(&mut app);
        app.agent_chat.state = Some(State::Ready);

        poll_waits(&mut app, &ctx);
        let msg = wait_rx.try_recv().expect("accepted wait completes with snapshot");
        assert_eq!(msg["ok"], true, "{msg}");
        let waited = &msg["result"];
        assert_eq!(waited["document_id"], work_doc_id, "{waited}");
        assert_eq!(waited["state"], "ready", "{waited}");
        assert_eq!(waited["running"], false, "{waited}");
        assert_eq!(waited["timed_out"], false, "{waited}");
        assert_eq!(waited["closed"], false, "{waited}");
        assert!(waited["items"].as_array().is_some_and(|items| items.iter().any(|i| i["text"] == "Final reply on WorkTab")), "{waited}");
        assert!(waited["total"].as_u64() >= Some(3), "{waited}");
        assert_eq!(waited["next"], waited["total"], "{waited}");
        assert!(waited["changes"].as_array().is_some_and(|c| !c.is_empty()), "{waited}");
        assert_eq!(waited["model"]["bodies_count"], 1, "{waited}");
        assert_eq!(waited["model"]["document_revision"], work_rev, "{waited}");

        let fresh_err = wait_req(&mut app, &ctx, AssistantWait { document: doc("WorkTab"), ..empty_wait() })
            .0
            .expect_err("fresh non-owner wait rejected after turn ends");
        assert!(fresh_err.contains("belongs to the shown tab only"), "{fresh_err}");

        let after = list(&mut app).expect("lists after turn ends");
        assert_eq!(after["tabs"][0]["state"], "off", "{after}");
        assert_eq!(after["tabs"][1]["state"], "ready", "{after}");
    }

    /// Stop asks the agent to stop the running turn, on the shown tab and on one behind it, and
    /// does nothing to one that is idle.
    #[test]
    fn stop_cancels_the_running_turn_on_the_named_tab() {
        let (mut app, shown, ctx) = fixture();
        let hidden = tab_behind(&mut app, "Behind", None);
        let idle = stop(&mut app, AssistantStop { document: None, conversation: None }).expect("idle");
        assert_eq!((idle["stopped"].as_bool(), idle["dropped_queued"].as_bool()), (Some(false), Some(false)), "{idle}");
        assert!(shown.calls().is_empty());

        send_to(&mut app, &ctx, doc("Behind"), "work").expect("sent");
        let stopped = stop(&mut app, AssistantStop { document: doc("Behind"), conversation: None }).expect("stopped");
        assert_eq!(stopped["stopped"], true, "{stopped}");
        assert_eq!(hidden.calls(), ["prompt: work", "cancel"]);
        assert!(shown.calls().is_empty());
        assert!(behind(&mut app).stopped);

        send_to(&mut app, &ctx, None, "shown work").expect("sent");
        assert_eq!(stop(&mut app, AssistantStop { document: None, conversation: None }).expect("stopped")["stopped"], true);
        assert_eq!(shown.calls(), ["prompt: shown work", "cancel"]);
        assert!(app.agent_chat.stopped);
    }

    /// What a harness reads back: a page of the transcript, the changes of the turns, what waits
    /// for approval, the failed calls and the design's feature errors.
    #[test]
    fn read_pages_the_transcript_and_reports_changes_failures_approvals_and_feature_errors() {
        let (mut app, _probe, _ctx) = fixture();
        app.run("solid.box", json!({"length": 10, "width": 10, "height": 10, "corner": [0, 0, 0]})).expect("a box");
        let broken = app.session.model.results.first_mut().expect("a feature was built");
        broken.error = Some("Fillet failed: the radius is too large".into());
        let broken_id = broken.id;
        let chat = &mut app.agent_chat;
        chat.push(Item::User {
            text: "Fillet it".into(),
            image: false,
            pictures: Vec::new(),
            context: Chips::default(),
            files: Vec::new(),
            quotes: Vec::new(),
        });
        chat.push(Item::Tool {
            id: "t1".into(),
            title: "solid.fillet".into(),
            kind: "execute".into(),
            status: Some(ToolStatus::Failed),
            input: Some(json!({"command": "solid.fillet", "params": {"radius": 99}})),
            output: Some("the radius is too large for the edges".into()),
        });
        chat.push(Item::Tool {
            id: "t2".into(),
            title: "solid.box".into(),
            kind: "execute".into(),
            status: Some(ToolStatus::Completed),
            input: Some(json!({"command": "solid.box", "params": {}})),
            output: Some("ok".into()),
        });
        chat.push(Item::Notice { text: "The agent stopped answering".into(), error: true });
        chat.push(Item::Notice { text: "just so you know".into(), error: false });
        chat.push(Item::Changes {
            steps: 2,
            summary: vec!["+ Box1".into(), "~ Fillet2".into()],
            features: vec![1, 2],
            revision: Revision::of(&Arc::new(1u8)),
            history: Revision::of(&Arc::new(2u8)),
            undone: false,
        });
        chat.push(Item::Approval { id: 7, title: "file.save".into(), tool: "file.save".into(), answer: None });
        chat.push(Item::Approval { id: 6, title: "doc.open".into(), tool: "doc.open".into(), answer: Some(false) });

        let read = read_of(&mut app, None);
        assert_eq!((read["total"].as_u64(), read["next"].as_u64(), read["has_more"].as_bool()), (Some(8), Some(8), Some(false)), "{read}");
        assert_eq!(read["items"].as_array().map(Vec::len), Some(8));
        assert_eq!(read["items"][1]["status"], "failed");
        let failures = read["failures"].as_array().expect("failures");
        assert_eq!(failures.len(), 2, "{read}");
        assert_eq!(failures[0]["command"], "solid.fillet");
        assert_eq!(failures[0]["params"], json!({"radius": 99}));
        assert_eq!(failures[0]["error"], "the radius is too large for the edges");
        assert_eq!(failures[1]["source"], "notice");
        assert_eq!(failures[1]["command"], Value::Null);
        for f in failures {
            assert_eq!(f["document_id"], read["document_id"], "{f}");
            assert_eq!(f["revision"], read["revision"], "{f}");
        }
        assert_eq!(read["changes"][0]["summary"], json!(["+ Box1", "~ Fillet2"]));
        assert_eq!((read["changes"][0]["steps"].as_u64(), read["changes"][0]["features"].clone()), (Some(2), json!([1, 2])));
        assert_eq!(read["waiting_approvals"].as_array().map(Vec::len), Some(1), "{read}");
        assert_eq!(read["waiting_approvals"][0]["title"], "file.save");
        let errors = read["feature_errors"].as_array().expect("feature errors");
        assert_eq!(errors.len(), 1, "{read}");
        assert_eq!((errors[0]["feature"].as_u64(), errors[0]["error"].as_str()), (Some(broken_id), Some("Fillet failed: the radius is too large")));

        // Pages: the newest `limit` without `since`, then on from where one ended.
        let tail = read_with(&mut app, None, Some(3));
        assert_eq!((tail["since"].as_u64(), tail["next"].as_u64(), tail["has_more"].as_bool()), (Some(5), Some(8), Some(false)), "{tail}");
        assert_eq!(tail["items"][0]["index"], 5);
        let first = read_with(&mut app, Some(0), Some(3));
        assert_eq!((first["since"].as_u64(), first["next"].as_u64(), first["has_more"].as_bool()), (Some(0), Some(3), Some(true)), "{first}");
        let next = first["next"].as_u64();
        let second = read_with(&mut app, next, Some(3));
        assert_eq!(second["items"][0]["index"], 3, "{second}");
        // `since` also narrows the failures to the newer ones.
        let late = read_with(&mut app, Some(3), None);
        assert_eq!(late["failures"].as_array().map(Vec::len), Some(1), "{late}");
        assert_eq!(late["items"].as_array().map(Vec::len), Some(5));
        // Reading changes nothing in the conversation or the composer.
        assert_eq!(app.agent_chat.items.len(), 8);
    }

    fn read_with(app: &mut SolveApp, since: Option<u64>, limit: Option<usize>) -> Value {
        read(app, AssistantRead { since, limit, ..Default::default() }).expect("reads")
    }

    /// Long messages and tool output are cut to what fits an answer.
    #[test]
    fn long_texts_are_cut() {
        let (mut app, _probe, _ctx) = fixture();
        let long = "x".repeat(MAX_TEXT * 2);
        app.agent_chat.push(Item::Agent { thought: false, text: long });
        app.agent_chat.push(Item::Tool {
            id: "t".into(),
            title: "solid.box".into(),
            kind: "execute".into(),
            status: Some(ToolStatus::Failed),
            input: Some(json!({"command": "solid.box", "params": {"blob": "y".repeat(MAX_DETAIL * 2)}})),
            output: Some("z".repeat(MAX_DETAIL * 2)),
        });
        let read = read_of(&mut app, None);
        assert!(read["items"][0]["text"].as_str().is_some_and(|t| t.chars().count() <= MAX_TEXT + 1), "agent text cut");
        assert!(read["failures"][0]["error"].as_str().is_some_and(|t| t.chars().count() <= MAX_DETAIL + 1), "error cut");
        assert!(read["failures"][0]["params"].is_string(), "a long params object is sent as cut text: {}", read["failures"][0]["params"]);
    }

    /// Prompts and documents that cannot be used are refused before anything happens.
    #[test]
    fn bad_prompts_and_documents_are_refused() {
        let (mut app, probe, ctx) = fixture();
        for prompt in ["", "   \n\t "] {
            let error = send_to(&mut app, &ctx, None, prompt).expect_err("empty");
            assert!(error.contains("non-empty"), "{error}");
        }
        let error = send_to(&mut app, &ctx, None, &"a".repeat(MAX_PROMPT + 1)).expect_err("too long");
        assert!(error.contains("longer than"), "{error}");
        let error = send_to(&mut app, &ctx, doc("Nothing"), "hello").expect_err("no such tab");
        assert!(error.contains("no Assistant tab matches `Nothing`"), "{error}");
        // Two tabs of one title are not guessed between.
        let _a = tab_behind(&mut app, "Twin", None);
        app.session.doc_mut().name = "Twin".into();
        let error = send_to(&mut app, &ctx, doc("Twin"), "hello").expect_err("ambiguous");
        assert!(error.contains("names 2 tabs"), "{error}");
        assert!(probe.calls().is_empty() && app.agent_chat.items.is_empty());
    }

    /// The bridge is the app's own: no engine command (so no plugin reaches it, as a plugin only
    /// runs commands of the catalog), no method that answers the person's questions.
    #[test]
    fn the_bridge_is_no_engine_command_and_has_no_approval_method() {
        for id in [
            "assistant.list",
            "assistant.read",
            "assistant.send",
            "assistant.stop",
            "assistant.reset",
            "assistant.wait",
            "assistant.approve",
            "assistant.permission",
        ] {
            assert!(solidcraft_engine_app::find_command(id).is_none(), "{id} is an engine command");
        }
        assert!(solidcraft_engine_app::command_specs().iter().all(|c| !c.id.starts_with("assistant.")));
    }

    fn wait_req(
        app: &mut SolveApp,
        ctx: &egui::Context,
        q: AssistantWait,
    ) -> (Result<Option<Value>, String>, std::sync::mpsc::Receiver<ControlResponse>) {
        let (req, rx) = ControlRequest::new("assistant.wait", json!({}));
        let scope = vfs::current_scope();
        (wait(app, ctx, &req, q, scope), rx)
    }

    fn empty_wait() -> AssistantWait {
        AssistantWait::default()
    }

    /// `assistant.wait` returns immediately when the tab is already idle, failed, exited,
    /// awaiting sign-in, or paused waiting for approval.
    #[test]
    fn wait_returns_immediately_when_idle_failed_or_awaiting_approval() {
        let (mut app, _probe, ctx) = fixture();
        for state in [State::Ready, State::Off, State::Failed, State::Exited, State::NeedsAuth] {
            app.agent_chat.state = Some(state);
            let (res, _rx) = wait_req(&mut app, &ctx, empty_wait());
            let reply = res.expect("wait succeeds").expect("returns immediately");
            assert_eq!(reply["timed_out"], false, "{state:?}: {reply}");
            assert_eq!(reply["closed"], false, "{state:?}: {reply}");
            assert_eq!(reply["awaiting_approval"], false, "{state:?}: {reply}");
            assert_eq!(reply["state"], state.id(), "{state:?}: {reply}");
            assert!(app.assistant_waits.is_empty());
        }

        // Busy, but paused waiting for the person to approve a permission: wakes immediately.
        app.agent_chat.state = Some(State::Busy);
        app.agent_chat.push(Item::Permission { key: 1, title: "Run shell command".into(), options: Vec::new(), answer: None, plan: None });
        let (res, _rx) = wait_req(&mut app, &ctx, empty_wait());
        let reply = res.expect("wait succeeds").expect("awaiting approval returns immediately");
        assert_eq!(reply["timed_out"], false, "{reply}");
        assert_eq!(reply["awaiting_approval"], true, "{reply}");
        assert_eq!(reply["waiting_approvals"].as_array().map(Vec::len), Some(1), "{reply}");
        assert!(app.assistant_waits.is_empty());
    }

    /// A running tab parks the `assistant.wait` reply without blocking and completes it on a
    /// later tick when the turn ends, pauses for approval, emits new items past `since`, or
    /// times out.
    #[test]
    fn wait_defers_while_running_and_completes_on_finish_approval_new_items_or_timeout() {
        // 1. Finishes on a later tick.
        let (mut app, _probe, ctx) = fixture();
        app.agent_chat.state = Some(State::Busy);
        let (res, rx) = wait_req(&mut app, &ctx, AssistantWait { timeout_ms: Some(10_000), ..empty_wait() });
        assert!(res.expect("parked").is_none());
        assert_eq!(app.assistant_waits.len(), 1);
        assert!(rx.try_recv().is_err(), "still waiting while busy");

        app.agent_chat.push(Item::Agent { thought: false, text: "Done!".into() });
        app.agent_chat.state = Some(State::Ready);
        poll_waits(&mut app, &ctx);
        let reply = rx.try_recv().expect("completed after state became Ready");
        assert_eq!(reply["ok"], true, "{reply}");
        assert_eq!(reply["result"]["timed_out"], false, "{reply}");
        assert_eq!(reply["result"]["state"], "ready", "{reply}");
        assert_eq!(reply["result"]["items"][0]["text"], "Done!", "{reply}");
        assert!(app.assistant_waits.is_empty());

        // 2. Pauses for approval on a later tick while still Busy.
        app.agent_chat.state = Some(State::Busy);
        let (res, rx) = wait_req(&mut app, &ctx, AssistantWait { timeout_ms: Some(10_000), ..empty_wait() });
        assert!(res.expect("parked").is_none());
        app.agent_chat.push(Item::Permission { key: 2, title: "Save part.sc".into(), options: Vec::new(), answer: None, plan: None });
        poll_waits(&mut app, &ctx);
        let reply = rx.try_recv().expect("completed when approval requested");
        assert_eq!(reply["ok"], true, "{reply}");
        assert_eq!(reply["result"]["timed_out"], false, "{reply}");
        assert_eq!(reply["result"]["awaiting_approval"], true, "{reply}");

        // 3. Emits new items past `since` while still Busy.
        let (mut app, _probe, ctx) = fixture();
        app.agent_chat.state = Some(State::Busy);
        let (res, rx) = wait_req(&mut app, &ctx, AssistantWait { since: Some(0), timeout_ms: Some(10_000), ..empty_wait() });
        assert!(res.expect("parked").is_none());
        app.agent_chat.push(Item::Agent { thought: false, text: "Step 1".into() });
        poll_waits(&mut app, &ctx);
        let reply = rx.try_recv().expect("woke on new item past since");
        assert_eq!(reply["ok"], true, "{reply}");
        assert_eq!(reply["result"]["timed_out"], false, "{reply}");
        assert_eq!(reply["result"]["running"], true, "{reply}");
        assert_eq!(reply["result"]["items"].as_array().map(Vec::len), Some(1), "{reply}");

        // 4. Timeout expires while still Busy.
        let (mut app, _probe, ctx) = fixture();
        app.agent_chat.state = Some(State::Busy);
        let (res, rx) = wait_req(&mut app, &ctx, AssistantWait { timeout_ms: Some(500), ..empty_wait() });
        assert!(res.expect("parked").is_none());
        let past = web_time::Instant::now() + Duration::from_secs(2);
        poll_waits_at(&mut app, &ctx, past);
        let reply = rx.try_recv().expect("timed out");
        assert_eq!(reply["ok"], true, "{reply}");
        assert_eq!(reply["result"]["timed_out"], true, "{reply}");
        assert_eq!(reply["result"]["running"], true, "{reply}");
        assert!(app.assistant_waits.is_empty());
    }

    /// Multi-tab `assistant.wait {documents: [...]}` wakes as soon as any watched tab finishes
    /// (or closes), and reports `timed_out: true` if all remain busy past `timeout_ms`.
    #[test]
    fn wait_multi_tab_wakes_when_one_tab_finishes_or_times_out() {
        let (mut app, _shown, ctx) = fixture();
        app.session.doc_mut().name = "Alpha".into();
        let _hidden = tab_behind(&mut app, "Beta", None);
        app.agent_chat.state = Some(State::Busy);
        behind(&mut app).state = Some(State::Busy);

        let docs = Some(vec![IdOrName::Name("Alpha".into()), IdOrName::Name("Beta".into())]);
        let (res, rx) = wait_req(&mut app, &ctx, AssistantWait { documents: docs.clone(), timeout_ms: Some(10_000), ..empty_wait() });
        assert!(res.expect("parked").is_none());
        assert!(rx.try_recv().is_err());

        // Only Beta finishes: multi-tab wait wakes immediately.
        behind(&mut app).state = Some(State::Ready);
        poll_waits(&mut app, &ctx);
        let reply = rx.try_recv().expect("woke when Beta finished");
        assert_eq!(reply["ok"], true, "{reply}");
        assert_eq!(reply["result"]["timed_out"], false, "{reply}");
        let rows = reply["result"]["tabs"].as_array().expect("tabs");
        assert_eq!(rows.len(), 2, "{reply}");
        assert_eq!((rows[0]["title"].as_str(), rows[0]["running"].as_bool()), (Some("Alpha"), Some(true)));
        assert_eq!((rows[1]["title"].as_str(), rows[1]["running"].as_bool()), (Some("Beta"), Some(false)));

        // Both busy again: timeout expires.
        behind(&mut app).state = Some(State::Busy);
        let (res, rx) = wait_req(&mut app, &ctx, AssistantWait { documents: docs.clone(), timeout_ms: Some(100), ..empty_wait() });
        assert!(res.expect("parked").is_none());
        poll_waits_at(&mut app, &ctx, web_time::Instant::now() + Duration::from_secs(1));
        let reply = rx.try_recv().expect("timed out");
        assert_eq!(reply["ok"], true, "{reply}");
        assert_eq!(reply["result"]["timed_out"], true, "{reply}");

        // Closing one watched tab wakes immediately with `closed: true` on that tab.
        let (res, rx) = wait_req(&mut app, &ctx, AssistantWait { documents: docs, timeout_ms: Some(10_000), ..empty_wait() });
        assert!(res.expect("parked").is_none());
        crate::documents::close(&mut app, 1, true);
        poll_waits(&mut app, &ctx);
        let reply = rx.try_recv().expect("woke when Beta closed");
        assert_eq!(reply["ok"], true, "{reply}");
        assert_eq!(reply["result"]["timed_out"], false, "{reply}");
        assert_eq!(reply["result"]["tabs"][1]["closed"], true, "{reply}");
    }

    /// Hardening (#24085): a deferred startup failure (`Event::Error` or `Event::Exited` while
    /// `Starting`) clears `queued` so the tab is not wedged on subsequent `assistant.send` calls.
    #[test]
    fn deferred_startup_failure_clears_queued_prompt() {
        for event in [Event::Error("spawn failed".into()), Event::Exited { tail: vec!["boom".into()] }] {
            let (mut app, _probe, ctx) = app_starting();
            let held = send_to(&mut app, &ctx, None, "Make a bracket").expect("held while starting");
            assert_eq!(held["status"], "waiting_for_agent", "{held}");
            assert!(app.agent_chat.queued.is_some());

            app.agent_chat.on_event(event);
            assert_eq!(app.agent_chat.state(), State::Failed);
            assert!(app.agent_chat.queued.is_none(), "queued prompt must be cleared on startup failure");
            let listed = list(&mut app).expect("lists");
            assert_eq!(listed["tabs"][0]["queued"], 0, "{listed}");
            // Sending again is no longer blocked by "another message already waits".
            let retry = send_to(&mut app, &ctx, None, "Retry");
            assert!(retry.as_ref().err().is_none_or(|e| !e.contains("already waits")), "must not wedge after startup failure: {retry:?}");
        }
    }

    /// Hardening (#24085): once the transcript ring buffer evicts items past `MAX_ITEMS`, stale
    /// `since` cursors report `truncated: true` while non-evicted cursors keep monotonic indices.
    #[test]
    fn transcript_eviction_reports_truncation_and_keeps_monotonic_cursors() {
        let (mut app, _probe, ctx) = fixture();
        let cap = super::super::MAX_ITEMS;
        let dropped = (cap / 10) as u64;
        for i in 0..=cap {
            app.agent_chat.push(Item::Notice { text: format!("item-{i}"), error: false });
        }
        assert_eq!(app.agent_chat.evicted_items, dropped);
        let expected_total = (cap + 1) as u64;

        // Stale cursor before `evicted_items`: reports `truncated: true` and advances to `dropped`.
        let stale = read_with(&mut app, Some(5), Some(3));
        assert_eq!(stale["truncated"], true, "{stale}");
        assert_eq!(stale["total"], expected_total, "{stale}");
        assert_eq!(stale["since"], dropped, "{stale}");
        assert_eq!(stale["next"], dropped + 3, "{stale}");
        assert_eq!(stale["items"][0]["index"], dropped, "{stale}");
        assert_eq!(stale["items"][0]["text"], format!("item-{dropped}"), "{stale}");

        // Non-evicted cursor near the tail: `truncated: false` and exact monotonic indices.
        let recent_since = expected_total - 4;
        let recent = read_with(&mut app, Some(recent_since), Some(10));
        assert_eq!(recent["truncated"], false, "{recent}");
        assert_eq!(recent["since"], recent_since, "{recent}");
        assert_eq!(recent["next"], expected_total, "{recent}");
        assert_eq!(recent["items"].as_array().map(Vec::len), Some(4), "{recent}");
        assert_eq!(recent["items"][0]["index"], recent_since, "{recent}");

        // `assistant.wait` with a stale cursor also surfaces `truncated: true`.
        let (res, _rx) = wait_req(&mut app, &ctx, AssistantWait { since: Some(0), limit: Some(2), ..empty_wait() });
        let waited = res.expect("wait succeeds").expect("idle returns immediately");
        assert_eq!(waited["truncated"], true, "{waited}");
        assert_eq!(waited["since"], dropped, "{waited}");
        assert_eq!(waited["next"], dropped + 2, "{waited}");
    }

    /// `assistant.wait` rejects invalid parameter combinations and refuses when the Assistant is
    /// turned off.
    #[test]
    fn wait_rejects_invalid_params_and_ai_disabled() {
        let (mut app, _probe, ctx) = fixture();
        let bad_cases = [
            AssistantWait { document: doc("A"), documents: Some(vec![IdOrName::Name("A".into())]), ..empty_wait() },
            AssistantWait { documents: Some(vec![IdOrName::Name("A".into())]), since: Some(0), ..empty_wait() },
            AssistantWait { documents: Some(Vec::new()), ..empty_wait() },
            AssistantWait { documents: Some(vec![IdOrName::Name("A".into()); MAX_WAIT_DOCUMENTS + 1]), ..empty_wait() },
            AssistantWait { timeout_ms: Some(MAX_WAIT_TIMEOUT_MS + 1), ..empty_wait() },
            AssistantWait { document: doc("Missing"), ..empty_wait() },
        ];
        for q in bad_cases {
            let (res, _rx) = wait_req(&mut app, &ctx, q);
            assert!(res.is_err(), "expected invalid params to be refused");
        }
        assert!(app.assistant_waits.is_empty());

        app.preferences.ai_features = false;
        let (res, _rx) = wait_req(&mut app, &ctx, empty_wait());
        let error = res.expect_err("refused while AI is off");
        assert!(error.contains("Assistant is turned off"), "{error}");
    }

    /// `summary_only` strips intermediate tool-call noise while keeping the latest assistant
    /// reply, error notices and pending approvals; `include_model_summary` (and settled
    /// `assistant.wait` replies) include compact model counts and failed features (#24085).
    #[test]
    fn read_and_wait_support_summary_only_and_model_summary() {
        let (mut app, _probe, ctx) = fixture();
        app.run("solid.box", json!({"length": 10, "width": 10, "height": 10, "corner": [0, 0, 0]})).expect("a box");
        let broken = app.session.model.results.first_mut().expect("a feature");
        broken.error = Some("Shell thickness invalid".into());
        let broken_id = broken.id;

        let chat = &mut app.agent_chat;
        chat.push(Item::User {
            text: "Build housing".into(),
            image: false,
            pictures: Vec::new(),
            context: Chips::default(),
            files: Vec::new(),
            quotes: Vec::new(),
        });
        chat.push(Item::Agent { thought: true, text: "thinking...".into() });
        chat.push(Item::Tool {
            id: "t1".into(),
            title: "solid.box".into(),
            kind: "execute".into(),
            status: Some(ToolStatus::Completed),
            input: Some(json!({"command": "solid.box"})),
            output: Some("ok".into()),
        });
        chat.push(Item::Agent { thought: false, text: "Intermediate note".into() });
        chat.push(Item::Tool {
            id: "t2".into(),
            title: "solid.shell".into(),
            kind: "execute".into(),
            status: Some(ToolStatus::Completed),
            input: Some(json!({"command": "solid.shell"})),
            output: Some("ok".into()),
        });
        chat.push(Item::Notice { text: "Shell warning".into(), error: true });
        chat.push(Item::Agent { thought: false, text: "Final summary reply".into() });
        chat.push(Item::Permission { key: 9, title: "Export STL".into(), options: Vec::new(), answer: None, plan: None });

        // Default read: full transcript, no `model` key unless requested.
        let full = read_of(&mut app, None);
        assert_eq!(full["items"].as_array().map(Vec::len), Some(8), "{full}");
        assert!(full.get("model").is_none(), "{full}");

        // Compact read + model summary: skips user/thought/tools/earlier agent message.
        let compact = read(&mut app, AssistantRead { summary_only: true, include_model_summary: true, ..Default::default() }).expect("reads");
        assert_eq!(compact["summary_only"], true, "{compact}");
        assert_eq!(compact["next"], 8, "{compact}");
        let items = compact["items"].as_array().expect("items");
        assert_eq!(items.len(), 3, "{compact}");
        assert_eq!((items[0]["index"].as_u64(), items[0]["kind"].as_str()), (Some(5), Some("notice")));
        assert_eq!((items[1]["index"].as_u64(), items[1]["text"].as_str()), (Some(6), Some("Final summary reply")));
        assert_eq!((items[2]["index"].as_u64(), items[2]["kind"].as_str()), (Some(7), Some("permission")));
        let model = &compact["model"];
        assert_eq!(model["document_revision"], compact["revision"], "{model}");
        assert_eq!(model["bodies_count"], 1, "{model}");
        assert_eq!(model["features_count"], 1, "{model}");
        assert_eq!(model["failed_features"].as_array().map(Vec::len), Some(1), "{model}");
        assert_eq!(
            (model["failed_features"][0]["id"].as_u64(), model["failed_features"][0]["error"].as_str()),
            (Some(broken_id), Some("Shell thickness invalid"))
        );

        // Settled `assistant.wait` with `summary_only: true` automatically includes `model`.
        let (res, _rx) = wait_req(&mut app, &ctx, AssistantWait { summary_only: true, ..empty_wait() });
        let waited = res.expect("wait succeeds").expect("settled returns immediately");
        assert_eq!(waited["summary_only"], true, "{waited}");
        assert_eq!(waited["items"].as_array().map(Vec::len), Some(3), "{waited}");
        assert_eq!(waited["model"]["features_count"], 1, "{waited}");
        assert_eq!(waited["model"]["bodies_count"], 1, "{waited}");
    }

    /// `assistant.reset` stops a running turn, clears conversation items/evicted cursor/queues
    /// while leaving composer text and design geometry untouched, switches configured agents by
    /// id or display name, and refuses unknown agent names with the available list (#24085).
    #[test]
    fn reset_clears_conversation_switches_agent_and_refuses_unknown_agent() {
        let (mut app, probe, ctx) = fixture();
        app.preferences.agents.push(agents::AgentConfig { id: "agent-a".into(), name: "Fast Coder".into(), ..Default::default() });
        app.preferences.agents.push(agents::AgentConfig { id: "agent-b".into(), name: "Deep Reviewer".into(), ..Default::default() });
        app.agent_chat.agent_id = Some("agent-a".into());
        app.agent_chat.running_id = "agent-a".into();
        app.agent_chat.input = "keep my unsent draft".into();
        app.run("solid.box", json!({"length": 10, "width": 10, "height": 10, "corner": [0, 0, 0]})).expect("a box");

        send_to(&mut app, &ctx, None, "First task").expect("started");
        app.agent_chat.evicted_items = 200;
        app.agent_chat.pending.push(Pending {
            text: "queued".into(),
            image: false,
            context: Chips::default(),
            files: Vec::new(),
            quotes: Vec::new(),
        });

        // Unknown agent is refused atomically, listing available agents, without clearing state.
        let err = reset(&mut app, AssistantReset { document: None, conversation: None, agent: Some("missing-agent".into()), model: None })
            .expect_err("unknown agent refused");
        assert!(err.contains("unknown agent `missing-agent`") && err.contains("agent-a") && err.contains("Deep Reviewer"), "{err}");
        assert_eq!(app.agent_chat.state(), State::Busy);
        assert!(!app.agent_chat.items.is_empty());

        // Reset without switching agent: cancels active turn, clears history/queues/eviction,
        // starts a fresh backend session, leaves composer draft and design geometry untouched.
        let reply = reset(&mut app, AssistantReset { document: None, conversation: None, agent: None, model: None }).expect("reset succeeds");
        assert_eq!(reply["reset"], true, "{reply}");
        assert_eq!(reply["agent"], "agent-a", "{reply}");
        assert!(app.agent_chat.items.is_empty());
        assert_eq!(app.agent_chat.evicted_items, 0);
        assert!(app.agent_chat.pending.is_empty());
        assert!(app.agent_chat.queued.is_none());
        assert_eq!(app.agent_chat.input, "keep my unsent draft");
        assert_eq!(app.session.doc.features.len(), 1, "design geometry untouched");
        assert!(probe.calls().iter().any(|c| c == "cancel"), "{:?}", probe.calls());
        assert!(probe.calls().iter().any(|c| c == "new_session"), "{:?}", probe.calls());

        // Reset switching agent by display name: disconnects old backend and updates agent_id.
        let switched = reset(&mut app, AssistantReset { document: None, conversation: None, agent: Some("Deep Reviewer".into()), model: None })
            .expect("switch succeeds");
        assert_eq!(switched["reset"], true, "{switched}");
        assert_eq!(switched["agent"], "agent-b", "{switched}");
        assert_eq!(app.agent_chat.agent_id.as_deref(), Some("agent-b"));
        assert!(app.agent_chat.backend.is_none(), "old backend disconnected on agent switch");
        assert_eq!(app.agent_chat.state(), State::Off);

        // Background tab reset leaves active tab untouched.
        let hidden = tab_behind(&mut app, "Behind", None);
        send_to(&mut app, &ctx, doc("Behind"), "bg task").expect("bg started");
        app.agent_chat.push(Item::Notice { text: "keep active".into(), error: false });
        let bg = reset(&mut app, AssistantReset { document: doc("Behind"), conversation: None, agent: Some("agent-a".into()), model: None })
            .expect("bg reset");
        assert_eq!((bg["reset"].as_bool(), bg["agent"].as_str()), (Some(true), Some("agent-a")), "{bg}");
        assert!(behind(&mut app).items.is_empty());
        assert!(hidden.calls().iter().any(|c| c == "cancel"));
        assert_eq!(app.agent_chat.items.len(), 1, "active tab untouched");
    }

    /// A wait accepted on Main stays bound to Main even if the user opens an idle Dedicated
    /// conversation on the same tab; and a wait accepted on Dedicated reports `closed: true` if
    /// Dedicated is closed while the tab stays open.
    #[test]
    fn wait_stays_bound_to_accepted_conversation_across_dedicated_open_and_close() {
        let (mut app, _probe, ctx) = fixture();
        app.preferences.agent_shared_session = true;
        app.agent_chat.state = Some(State::Busy);
        let (res, rx) = wait_req(&mut app, &ctx, AssistantWait { timeout_ms: Some(10_000), ..empty_wait() });
        assert!(res.expect("parked").is_none());

        // Opening an idle Dedicated assistant on the same tab must not complete Main's wait.
        crate::agent_chat::open_dedicated_chat(&mut app, None);
        app.agent_chat.state = Some(State::Ready);
        poll_waits(&mut app, &ctx);
        assert!(rx.try_recv().is_err(), "Main wait must not wake from newly opened idle Dedicated");

        // Starting a wait on the Dedicated conversation while it is Busy, then closing Dedicated,
        // reports `closed: true` instead of returning Main's state.
        app.agent_chat.state = Some(State::Busy);
        let (ded_res, ded_rx) = wait_req(&mut app, &ctx, AssistantWait { timeout_ms: Some(10_000), ..empty_wait() });
        assert!(ded_res.expect("dedicated wait parked").is_none());
        crate::agent_chat::close_dedicated_chat(&mut app);
        poll_waits(&mut app, &ctx);
        let ded_reply = ded_rx.try_recv().expect("closing Dedicated must wake its wait as closed");
        assert_eq!(ded_reply["ok"], true, "{ded_reply}");
        assert_eq!(ded_reply["result"]["closed"], true, "{ded_reply}");
        assert!(rx.try_recv().is_err(), "Main is still Busy so Main's wait stays parked");

        // Once Main becomes Ready, Main's wait completes cleanly.
        app.agent_chat.state = Some(State::Ready);
        poll_waits(&mut app, &ctx);
        let main_reply = rx.try_recv().expect("Main wait completes once Main settles");
        assert_eq!(main_reply["ok"], true, "{main_reply}");
        assert_eq!(main_reply["result"]["closed"], false, "{main_reply}");
        assert_eq!(main_reply["result"]["state"], "ready", "{main_reply}");
    }

    #[test]
    fn dedicated_with_shared_pref_toggled_off_still_handles_omitted_read_send_stop_reset() {
        let (mut app, _main_probe, ctx) = fixture();
        app.preferences.agent_shared_session = true;
        crate::agent_chat::open_dedicated_chat(&mut app, None);
        let ded_probe = Probe::default();
        app.agent_chat.backend = Some(Box::new(ded_probe.clone()));
        app.agent_chat.state = Some(State::Ready);

        // Simulate unchecking "Keep one chat across design tabs" before OK/Apply closes dedicated tabs.
        app.preferences.agent_shared_session = false;
        let sent = send(&mut app, &ctx, AssistantSend { prompt: "still dedicated".into(), document: None, conversation: None })
            .expect("omitted send continues routing to open dedicated chat");
        assert_eq!(sent["status"], "started", "{sent}");
        assert_eq!(ded_probe.calls(), ["prompt: still dedicated"]);

        let snap =
            read(&mut app, AssistantRead { conversation: None, ..Default::default() }).expect("omitted read continues reading open dedicated chat");
        assert!(snap["items"].as_array().unwrap().iter().any(|i| i["text"] == "still dedicated"), "{snap}");

        let stopped =
            stop(&mut app, AssistantStop { document: None, conversation: None }).expect("omitted stop continues stopping open dedicated chat");
        assert_eq!(stopped["stopped"], true, "{stopped}");
        assert_eq!(ded_probe.calls(), ["prompt: still dedicated", "cancel"]);

        let cleared = reset(&mut app, AssistantReset { document: None, conversation: None, agent: None, model: None })
            .expect("omitted reset clears and reports open dedicated chat without error");
        assert_eq!(cleared["reset"], true, "{cleared}");
        let after = read(&mut app, AssistantRead { conversation: None, ..Default::default() }).expect("read after reset");
        assert_eq!(after["items"].as_array().map(Vec::len), Some(0), "{after}");
    }

    #[test]
    fn conversation_selector_routes_read_between_main_and_dedicated() {
        let (mut app, main_probe, ctx) = fixture();
        app.preferences.agent_shared_session = true;
        app.session.doc_mut().name = "Shown".into();

        let no_ded = read(&mut app, AssistantRead { conversation: Some(ConversationParam::Dedicated), ..Default::default() })
            .expect_err("absent dedicated read refused");
        assert!(no_ded.contains("no dedicated assistant"), "{no_ded}");

        crate::agent_chat::open_dedicated_chat(&mut app, None);
        let ded_probe = Probe::default();
        app.agent_chat.backend = Some(Box::new(ded_probe.clone()));
        app.agent_chat.state = Some(State::Ready);

        send(&mut app, &ctx, AssistantSend { prompt: "main note".into(), document: None, conversation: Some(ConversationParam::Main) }).unwrap();
        send(&mut app, &ctx, AssistantSend { prompt: "ded note".into(), document: None, conversation: Some(ConversationParam::Dedicated) }).unwrap();
        assert_eq!(main_probe.calls(), ["prompt: main note"]);
        assert_eq!(ded_probe.calls(), ["prompt: ded note"]);

        // View 1: Dedicated shown.
        let main_in_ded_view = read(&mut app, AssistantRead { conversation: Some(ConversationParam::Main), ..Default::default() }).unwrap();
        assert!(main_in_ded_view["items"].as_array().unwrap().iter().any(|i| i["text"] == "main note"));
        assert!(!main_in_ded_view["items"].as_array().unwrap().iter().any(|i| i["text"] == "ded note"));
        let ded_in_ded_view = read(&mut app, AssistantRead { conversation: Some(ConversationParam::Dedicated), ..Default::default() }).unwrap();
        assert!(ded_in_ded_view["items"].as_array().unwrap().iter().any(|i| i["text"] == "ded note"));

        // View 2: Main shown.
        crate::agent_chat::switch_chat_view(&mut app, false);
        let ded_in_main_view = read(&mut app, AssistantRead { conversation: Some(ConversationParam::Dedicated), ..Default::default() }).unwrap();
        assert!(ded_in_main_view["items"].as_array().unwrap().iter().any(|i| i["text"] == "ded note"));
        let main_in_main_view = read(&mut app, AssistantRead { conversation: Some(ConversationParam::Main), ..Default::default() }).unwrap();
        assert!(main_in_main_view["items"].as_array().unwrap().iter().any(|i| i["text"] == "main note"));
    }

    #[test]
    fn conversation_selector_routes_send_between_main_and_dedicated_and_connects_shared_main() {
        let (mut app, main_probe, ctx) = fixture();
        app.preferences.agent_shared_session = true;

        let no_ded = send(&mut app, &ctx, AssistantSend { prompt: "hi".into(), document: None, conversation: Some(ConversationParam::Dedicated) })
            .expect_err("absent dedicated send refused");
        assert!(no_ded.contains("no dedicated assistant"), "{no_ded}");

        crate::agent_chat::open_dedicated_chat(&mut app, None);
        let ded_probe = Probe::default();
        app.agent_chat.backend = Some(Box::new(ded_probe.clone()));
        app.agent_chat.state = Some(State::Ready);

        // Sending "main" connects parked Main when State::Off via `connect_shared_main` without touching Dedicated.
        if let Some(main) = app.docs.shared_agent_chat.as_deref_mut() {
            main.backend = None;
            main.state = Some(State::Off);
        }
        let err = send(&mut app, &ctx, AssistantSend { prompt: "wake main".into(), document: None, conversation: Some(ConversationParam::Main) })
            .expect_err("connect attempt on parked Main with no installed agent fails cleanly");
        assert!(err.contains("could not start"), "{err}");
        assert_eq!(app.agent_chat.state(), State::Ready);
        assert!(app.agent_chat.items.is_empty());
        assert_eq!(app.docs.shared_agent_chat.as_ref().and_then(|c| c.picking), Some(true));

        // Restore ready backend on parked Main and send to both independently.
        if let Some(main) = app.docs.shared_agent_chat.as_deref_mut() {
            main.backend = Some(Box::new(main_probe.clone()));
            main.state = Some(State::Ready);
        }
        let s_main =
            send(&mut app, &ctx, AssistantSend { prompt: "for main".into(), document: None, conversation: Some(ConversationParam::Main) }).unwrap();
        assert_eq!(s_main["status"], "started");
        let s_ded =
            send(&mut app, &ctx, AssistantSend { prompt: "for dedicated".into(), document: None, conversation: Some(ConversationParam::Dedicated) })
                .unwrap();
        assert_eq!(s_ded["status"], "started");
        assert_eq!(main_probe.calls(), ["prompt: for main"]);
        assert_eq!(ded_probe.calls(), ["prompt: for dedicated"]);
    }

    #[test]
    fn conversation_selector_routes_stop_between_main_and_dedicated() {
        let (mut app, main_probe, ctx) = fixture();
        app.preferences.agent_shared_session = true;

        let no_ded = stop(&mut app, AssistantStop { document: None, conversation: Some(ConversationParam::Dedicated) })
            .expect_err("absent dedicated stop refused");
        assert!(no_ded.contains("no dedicated assistant"), "{no_ded}");

        crate::agent_chat::open_dedicated_chat(&mut app, None);
        let ded_probe = Probe::default();
        app.agent_chat.backend = Some(Box::new(ded_probe.clone()));
        app.agent_chat.state = Some(State::Ready);

        // 1. Both Busy in Dedicated view: stop "main" stops parked Main, leaving displayed Dedicated Busy.
        send(&mut app, &ctx, AssistantSend { prompt: "m1".into(), document: None, conversation: Some(ConversationParam::Main) }).unwrap();
        send(&mut app, &ctx, AssistantSend { prompt: "d1".into(), document: None, conversation: Some(ConversationParam::Dedicated) }).unwrap();
        let stop_m = stop(&mut app, AssistantStop { document: None, conversation: Some(ConversationParam::Main) }).unwrap();
        assert_eq!(stop_m["stopped"], true);
        assert_eq!(main_probe.calls(), ["prompt: m1", "cancel"]);
        assert_eq!(ded_probe.calls(), ["prompt: d1"]);
        assert_eq!(app.agent_chat.state(), State::Busy);

        // 2. Stop displayed "dedicated" in Dedicated view.
        let stop_d = stop(&mut app, AssistantStop { document: None, conversation: Some(ConversationParam::Dedicated) }).unwrap();
        assert_eq!(stop_d["stopped"], true);
        assert_eq!(ded_probe.calls(), ["prompt: d1", "cancel"]);

        // 3. Switch to Main view: stop "main" stops displayed Main via `cancel(app)` without stopping parked Dedicated.
        crate::agent_chat::switch_chat_view(&mut app, false);
        app.agent_chat.state = Some(State::Ready);
        if let Some(d) = app.docs.active_tab_dedicated_chat.as_deref_mut() {
            d.state = Some(State::Ready);
        }
        send(&mut app, &ctx, AssistantSend { prompt: "m2".into(), document: None, conversation: Some(ConversationParam::Main) }).unwrap();
        send(&mut app, &ctx, AssistantSend { prompt: "d2".into(), document: None, conversation: Some(ConversationParam::Dedicated) }).unwrap();
        let stop_m_view = stop(&mut app, AssistantStop { document: None, conversation: Some(ConversationParam::Main) }).unwrap();
        assert_eq!(stop_m_view["stopped"], true);
        assert_eq!(main_probe.calls().iter().filter(|c| *c == "cancel").count(), 2);
        assert_eq!(ded_probe.calls().iter().filter(|c| *c == "cancel").count(), 1);
    }

    #[test]
    fn conversation_selector_routes_reset_for_main_and_dedicated_in_both_views() {
        let (mut app, main_probe, ctx) = fixture();
        app.preferences.agent_shared_session = true;

        let no_ded = reset(&mut app, AssistantReset { document: None, conversation: Some(ConversationParam::Dedicated), agent: None, model: None })
            .expect_err("absent dedicated reset refused");
        assert!(no_ded.contains("no dedicated assistant"), "{no_ded}");

        crate::agent_chat::open_dedicated_chat(&mut app, None);
        let ded_probe = Probe::default();
        app.agent_chat.backend = Some(Box::new(ded_probe.clone()));
        app.agent_chat.state = Some(State::Ready);

        // 1. Dedicated view shown: `reset` "main" clears parked Main while Dedicated stays intact.
        send(&mut app, &ctx, AssistantSend { prompt: "m1".into(), document: None, conversation: Some(ConversationParam::Main) }).unwrap();
        send(&mut app, &ctx, AssistantSend { prompt: "d1".into(), document: None, conversation: Some(ConversationParam::Dedicated) }).unwrap();
        let rst_main_in_ded =
            reset(&mut app, AssistantReset { document: None, conversation: Some(ConversationParam::Main), agent: None, model: None }).unwrap();
        assert_eq!(rst_main_in_ded["reset"], true);
        assert!(main_probe.calls().iter().any(|c| c == "cancel"));
        let m_after = read(&mut app, AssistantRead { conversation: Some(ConversationParam::Main), ..Default::default() }).unwrap();
        assert_eq!(m_after["items"].as_array().map(Vec::len), Some(0));
        let d_still = read(&mut app, AssistantRead { conversation: Some(ConversationParam::Dedicated), ..Default::default() }).unwrap();
        assert!(d_still["items"].as_array().unwrap().iter().any(|i| i["text"] == "d1"));

        // 2. Main view shown: `reset` "main" clears displayed Main, and `reset` "dedicated" clears parked Dedicated.
        crate::agent_chat::switch_chat_view(&mut app, false);
        app.agent_chat.state = Some(State::Ready);
        send(&mut app, &ctx, AssistantSend { prompt: "m2".into(), document: None, conversation: Some(ConversationParam::Main) }).unwrap();
        let rst_main_in_main =
            reset(&mut app, AssistantReset { document: None, conversation: Some(ConversationParam::Main), agent: None, model: None }).unwrap();
        assert_eq!(rst_main_in_main["reset"], true);
        let m_after2 = read(&mut app, AssistantRead { conversation: Some(ConversationParam::Main), ..Default::default() }).unwrap();
        assert_eq!(m_after2["items"].as_array().map(Vec::len), Some(0));

        let rst_ded =
            reset(&mut app, AssistantReset { document: None, conversation: Some(ConversationParam::Dedicated), agent: None, model: None }).unwrap();
        assert_eq!(rst_ded["reset"], true);
        assert!(ded_probe.calls().iter().any(|c| c == "cancel"));
        let d_after = read(&mut app, AssistantRead { conversation: Some(ConversationParam::Dedicated), ..Default::default() }).unwrap();
        assert_eq!(d_after["items"].as_array().map(Vec::len), Some(0));
    }

    #[test]
    fn conversation_selector_routes_wait_single_and_multi_tab_independently() {
        let (mut app, main_probe, ctx) = fixture();
        app.preferences.agent_shared_session = true;
        app.session.doc_mut().name = "Shown".into();

        let no_ded = wait_req(&mut app, &ctx, AssistantWait { conversation: Some(ConversationParam::Dedicated), ..empty_wait() })
            .0
            .expect_err("absent dedicated wait refused");
        assert!(no_ded.contains("no dedicated assistant"), "{no_ded}");

        crate::agent_chat::open_dedicated_chat(&mut app, None);
        let ded_probe = Probe::default();
        app.agent_chat.backend = Some(Box::new(ded_probe));
        app.agent_chat.state = Some(State::Ready);

        send(&mut app, &ctx, AssistantSend { prompt: "main wait".into(), document: None, conversation: Some(ConversationParam::Main) }).unwrap();
        let (w_main, rx_main) =
            wait_req(&mut app, &ctx, AssistantWait { conversation: Some(ConversationParam::Main), timeout_ms: Some(10_000), ..empty_wait() });
        assert!(w_main.expect("parked Main wait").is_none());

        app.agent_chat.state = Some(State::Busy);
        let (w_ded, rx_ded) =
            wait_req(&mut app, &ctx, AssistantWait { conversation: Some(ConversationParam::Dedicated), timeout_ms: Some(10_000), ..empty_wait() });
        assert!(w_ded.expect("parked Dedicated wait").is_none());

        // Toggling views keeps each wait pinned to the conversation it started on.
        crate::agent_chat::switch_chat_view(&mut app, false);
        app.agent_chat.state = Some(State::Ready);
        poll_waits(&mut app, &ctx);
        let main_done = rx_main.try_recv().expect("Main wait settles");
        assert!(main_done["result"]["items"].as_array().unwrap().iter().any(|i| i["text"] == "main wait"));
        assert!(rx_ded.try_recv().is_err(), "Dedicated is still Busy");
        if let Some(d) = app.docs.active_tab_dedicated_chat.as_deref_mut() {
            d.state = Some(State::Ready);
        }
        poll_waits(&mut app, &ctx);
        let _ = rx_ded.try_recv().expect("Dedicated wait settles");

        // Multi-tab `documents`: "dedicated" watches multiple dedicated tabs; "main" refuses two distinct tabs.
        let mut bg = Session::default();
        bg.doc_mut().name = "Other".into();
        crate::documents::open_tab(&mut app, bg).unwrap();
        crate::agent_chat::open_dedicated_chat(&mut app, None);
        let behind_probe = Probe::default();
        app.agent_chat.backend = Some(Box::new(behind_probe.clone()));
        app.agent_chat.state = Some(State::Busy);
        crate::documents::switch(&mut app, 0);

        let docs = vec![IdOrName::Name("Shown".into()), IdOrName::Name("Other".into())];
        let (many_ded, _) = wait_req(
            &mut app,
            &ctx,
            AssistantWait { documents: Some(docs.clone()), conversation: Some(ConversationParam::Dedicated), timeout_ms: Some(0), ..empty_wait() },
        );
        let many = many_ded.expect("multi-tab dedicated ok").expect("immediate");
        assert_eq!(many["tabs"].as_array().map(Vec::len), Some(2));
        assert_eq!(many["tabs"][1]["running"], true);

        let (many_main_err, _) = wait_req(
            &mut app,
            &ctx,
            AssistantWait { documents: Some(docs), conversation: Some(ConversationParam::Main), timeout_ms: Some(0), ..empty_wait() },
        );
        let err = many_main_err.expect_err("two tabs cannot both own Main");
        assert!(err.contains("Keep one chat across design tabs"), "{err}");

        // A tab behind with a Dedicated conversation: "main" is refused there, "dedicated" reads, stops and resets its own.
        let not_owner = read(&mut app, AssistantRead { document: doc("Other"), conversation: Some(ConversationParam::Main), ..Default::default() })
            .expect_err("a tab behind does not own Main, even with a Dedicated conversation");
        assert!(not_owner.contains("Keep one chat across design tabs"), "{not_owner}");
        let behind = read(&mut app, AssistantRead { document: doc("Other"), conversation: Some(ConversationParam::Dedicated), ..Default::default() })
            .expect("dedicated read on a tab behind");
        assert_eq!(behind["dedicated_chat"], true, "{behind}");
        let stopped = stop(&mut app, AssistantStop { document: doc("Other"), conversation: Some(ConversationParam::Dedicated) })
            .expect("dedicated stop on a tab behind");
        assert_eq!(stopped["stopped"], true, "{stopped}");
        assert_eq!(behind_probe.calls(), ["cancel"]);
        let cleared =
            reset(&mut app, AssistantReset { document: doc("Other"), conversation: Some(ConversationParam::Dedicated), agent: None, model: None })
                .expect("dedicated reset on a tab behind");
        assert_eq!(cleared["reset"], true, "{cleared}");
        let _ = main_probe;
    }

    #[test]
    fn conversation_selector_enforces_main_ownership_across_all_methods() {
        let (mut app, _main_probe, ctx) = fixture();
        app.preferences.agent_shared_session = true;
        app.session.doc_mut().name = "OwnerTab".into();
        let mut bg = Session::default();
        bg.doc_mut().name = "OtherTab".into();
        crate::documents::open_tab_behind(&mut app, bg).unwrap();

        // 1. Shown OwnerTab owns Main: non-owner OtherTab refuses `conversation: "main"` on all five methods.
        for err in [
            read(&mut app, AssistantRead { document: doc("OtherTab"), conversation: Some(ConversationParam::Main), ..Default::default() })
                .expect_err("read"),
            send(&mut app, &ctx, AssistantSend { prompt: "x".into(), document: doc("OtherTab"), conversation: Some(ConversationParam::Main) })
                .expect_err("send"),
            stop(&mut app, AssistantStop { document: doc("OtherTab"), conversation: Some(ConversationParam::Main) }).expect_err("stop"),
            reset(&mut app, AssistantReset { document: doc("OtherTab"), conversation: Some(ConversationParam::Main), agent: None, model: None })
                .expect_err("reset"),
            wait_req(&mut app, &ctx, AssistantWait { document: doc("OtherTab"), conversation: Some(ConversationParam::Main), ..empty_wait() })
                .0
                .expect_err("wait"),
        ] {
            assert!(err.contains("Keep one chat across design tabs"), "{err}");
        }

        // 2. OwnerTab starts a Main turn and user switches to OtherTab: now OtherTab refuses `conversation: "main"`
        // because background OwnerTab owns the running Main turn.
        send(&mut app, &ctx, AssistantSend { prompt: "bg main".into(), document: None, conversation: Some(ConversationParam::Main) }).unwrap();
        crate::documents::switch(&mut app, 1);
        for err in [
            read(&mut app, AssistantRead { conversation: Some(ConversationParam::Main), ..Default::default() }).expect_err("read shown non-owner"),
            send(&mut app, &ctx, AssistantSend { prompt: "x".into(), document: None, conversation: Some(ConversationParam::Main) })
                .expect_err("send shown non-owner"),
            stop(&mut app, AssistantStop { document: None, conversation: Some(ConversationParam::Main) }).expect_err("stop shown non-owner"),
            reset(&mut app, AssistantReset { document: None, conversation: Some(ConversationParam::Main), agent: None, model: None })
                .expect_err("reset shown non-owner"),
            wait_req(&mut app, &ctx, AssistantWait { conversation: Some(ConversationParam::Main), ..empty_wait() })
                .0
                .expect_err("wait shown non-owner"),
        ] {
            assert!(err.contains("running Assistant turn belongs to another tab"), "{err}");
        }
    }

    #[test]
    fn conversation_selector_respects_vfs_scope_with_explicit_conversation() {
        let root = scratch("selector-scope");
        let (inside, outside) = (root.join("inside"), root.join("outside"));
        std::fs::create_dir_all(&inside).unwrap();
        std::fs::create_dir_all(&outside).unwrap();
        let (open, secret) = (inside.join("open.sc"), outside.join("secret.sc"));
        std::fs::write(&open, b"{}").unwrap();
        std::fs::write(&secret, b"{}").unwrap();

        let (mut app, _probe, ctx) = fixture();
        app.preferences.agent_shared_session = true;
        app.session.doc_mut().name = "Shown".into();
        app.session.path = Some(open.to_string_lossy().into_owned());
        let _ = tab_behind(&mut app, "Hidden", Some(&secret.to_string_lossy()));

        let scope = Some(vfs::PathScope::new([inside]));
        vfs::scoped(scope, || {
            for conv in [ConversationParam::Main, ConversationParam::Dedicated] {
                for err in [
                    read(&mut app, AssistantRead { document: doc("Hidden"), conversation: Some(conv), ..Default::default() }).expect_err("read"),
                    send(&mut app, &ctx, AssistantSend { prompt: "x".into(), document: doc("Hidden"), conversation: Some(conv) }).expect_err("send"),
                    stop(&mut app, AssistantStop { document: doc("Hidden"), conversation: Some(conv) }).expect_err("stop"),
                    reset(&mut app, AssistantReset { document: doc("Hidden"), conversation: Some(conv), agent: None, model: None })
                        .expect_err("reset"),
                    wait_req(&mut app, &ctx, AssistantWait { document: doc("Hidden"), conversation: Some(conv), ..empty_wait() })
                        .0
                        .expect_err("wait"),
                ] {
                    assert!(err.contains("no Assistant tab matches") && !err.contains("secret.sc"), "{err}");
                }
            }
        });
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn conversation_selector_handles_non_shared_mode_errors_and_routing() {
        let (mut app, _probe, ctx) = fixture();
        app.preferences.agent_shared_session = true;
        crate::agent_chat::open_dedicated_chat(&mut app, None);
        app.preferences.agent_shared_session = false;

        // 1. In non-shared mode with `tab.dedicated_chat == true`, explicit "dedicated" AND "main" hit their dedicated errors.
        let ded_err = read(&mut app, AssistantRead { conversation: Some(ConversationParam::Dedicated), ..Default::default() })
            .expect_err("dedicated rejected in non-shared mode");
        assert!(ded_err.contains("no dedicated assistant"), "{ded_err}");
        let main_err = read(&mut app, AssistantRead { conversation: Some(ConversationParam::Main), ..Default::default() })
            .expect_err("main rejected on dedicated tab in non-shared mode");
        assert!(main_err.contains("no main conversation while Keep one chat across design tabs is off"), "{main_err}");

        // 2. Normal non-shared tab accepts `"main"` to drive its per-tab conversation.
        let (mut plain, _plain_probe, plain_ctx) = fixture();
        plain.preferences.agent_shared_session = false;
        send(&mut plain, &plain_ctx, AssistantSend { prompt: "per tab".into(), document: None, conversation: Some(ConversationParam::Main) })
            .expect("main works on regular tab when shared sessions are off");
        let snap = read(&mut plain, AssistantRead { conversation: Some(ConversationParam::Main), ..Default::default() })
            .expect("reads per-tab conversation");
        assert!(snap["items"].as_array().unwrap().iter().any(|i| i["text"] == "per tab"), "{snap}");
        let _ = ctx;
    }

    /// Open `document`'s dedicated assistant and give it a ready agent.
    fn open_ready(app: &mut SolveApp, document: Option<IdOrName>, index: usize) -> Probe {
        let reply = open(app, AssistantOpen { document, agent: None, model: None }).expect("opens");
        assert_eq!((&reply["opened"], &reply["dedicated_chat"], &reply["state"]), (&json!(true), &json!(true), &json!("off")), "{reply}");
        let probe = Probe::default();
        let chat = if index == app.docs.active {
            app.docs.active_tab_dedicated_chat.as_deref_mut().expect("parked beside Main")
        } else {
            &mut app.docs.slot_mut(index).expect("a tab behind").agent_chat
        };
        assert!(chat.dedicated, "a dedicated conversation");
        chat.backend = Some(Box::new(probe.clone()));
        chat.state = Some(State::Ready);
        probe
    }

    /// An external client opens a dedicated assistant on the shown tab and on one behind it, and both
    /// work at once beside Main, whose conversation stays the one shown with its draft.
    #[test]
    fn open_gives_shown_and_background_tabs_dedicated_assistants_that_work_at_once() {
        let (mut app, main_probe, ctx) = fixture();
        app.preferences.agent_shared_session = true;
        app.session.doc_mut().name = "Shown".into();
        let parked = tab_behind(&mut app, "Behind", None);
        app.agent_chat.input = "a half-written message".into();

        let behind_probe = open_ready(&mut app, doc("Behind"), 1);
        let shown_probe = open_ready(&mut app, None, 0);
        assert!(!app.docs.viewing_dedicated, "the panel still shows Main");
        assert_eq!(app.agent_chat.input, "a half-written message");
        assert!(parked.calls().iter().all(|c| !c.starts_with("prompt")), "the parked conversation got nothing");

        for (tab, prompt) in [("Behind", "fillet it"), ("Shown", "drill it")] {
            let sent =
                send(&mut app, &ctx, AssistantSend { prompt: prompt.into(), document: doc(tab), conversation: Some(ConversationParam::Dedicated) })
                    .expect("sent to the dedicated assistant");
            assert_eq!(sent["status"], "started", "{sent}");
        }
        send(&mut app, &ctx, AssistantSend { prompt: "plan".into(), document: doc("Shown"), conversation: Some(ConversationParam::Main) }).unwrap();
        assert_eq!(behind_probe.calls(), ["prompt: fillet it"]);
        assert_eq!(shown_probe.calls(), ["prompt: drill it"]);
        assert_eq!(main_probe.calls(), ["prompt: plan"]);
        let listed = list(&mut app).unwrap();
        for tab in listed["tabs"].as_array().unwrap() {
            assert_eq!((&tab["dedicated_chat"], &tab["running"]), (&json!(true), &json!(true)), "{listed}");
        }

        // Opening again keeps the one there, its turn included.
        let again = open(&mut app, AssistantOpen { document: doc("Behind"), agent: None, model: None }).unwrap();
        assert_eq!((&again["opened"], &again["running"]), (&json!(false), &json!(true)), "{again}");
        // Showing the tab behind shows its dedicated assistant, as one opened by hand.
        crate::documents::switch(&mut app, 1);
        assert!(app.docs.active_dedicated_chat && app.agent_chat.dedicated);
        assert!(app.agent_chat.items.iter().any(|i| matches!(i, Item::User { text, .. } if text == "fillet it")));
    }

    /// Closing stops the turn, gives the tab back to Main and leaves the other ones; a draft or a
    /// queued message in it is not thrown away.
    #[test]
    fn close_ends_a_dedicated_assistant_and_keeps_what_waits_in_it() {
        let (mut app, main_probe, ctx) = fixture();
        app.preferences.agent_shared_session = true;
        app.session.doc_mut().name = "Shown".into();
        let _ = tab_behind(&mut app, "Behind", None);
        let behind_probe = open_ready(&mut app, doc("Behind"), 1);
        let _shown_probe = open_ready(&mut app, None, 0);
        let ask = |app: &mut SolveApp, tab: &str| {
            send(app, &ctx, AssistantSend { prompt: "work".into(), document: doc(tab), conversation: Some(ConversationParam::Dedicated) }).unwrap()
        };
        ask(&mut app, "Behind");
        assert_eq!(ask(&mut app, "Behind")["status"], "queued");
        let kept = close(&mut app, AssistantClose { document: doc("Behind") }).expect_err("a queued message");
        assert!(kept.contains("wait in that dedicated assistant"), "{kept}");
        behind(&mut app).pending.clear();
        behind(&mut app).input = "my draft".into();
        assert!(close(&mut app, AssistantClose { document: doc("Behind") }).is_err(), "a draft");
        behind(&mut app).input.clear();

        let closed = close(&mut app, AssistantClose { document: doc("Behind") }).unwrap();
        assert_eq!((&closed["closed"], &closed["stopped"]), (&json!(true), &json!(true)), "{closed}");
        assert!(!app.docs.slot_mut(1).unwrap().dedicated_chat && behind(&mut app).backend.is_none());
        assert_eq!(behind_probe.calls(), ["prompt: work", "cancel"], "the turn was stopped and nothing more was sent");
        assert!(app.docs.active_dedicated_chat, "the shown tab keeps its own");
        let idle = close(&mut app, AssistantClose { document: None }).unwrap();
        assert_eq!((&idle["closed"], &idle["stopped"]), (&json!(true), &json!(false)), "{idle}");
        assert!(!app.docs.active_dedicated_chat && app.docs.active_tab_dedicated_chat.is_none());
        let none = close(&mut app, AssistantClose { document: None }).unwrap();
        assert_eq!(none["closed"], false, "{none}");
        send_to(&mut app, &ctx, None, "main again").expect("Main is as before");
        assert_eq!(main_probe.calls(), ["prompt: main again"]);
    }

    /// Closing also refuses a prompt waiting for the agent to start (`queued`) or attached files,
    /// and reports `stopped: true` when closing a dedicated assistant that is still `Starting`.
    #[test]
    fn close_refuses_queued_prompt_and_files_and_stops_starting_assistant() {
        let (mut app, _main_probe, ctx) = fixture();
        app.preferences.agent_shared_session = true;
        app.session.doc_mut().name = "Shown".into();
        let _ = tab_behind(&mut app, "Behind", None);
        let _behind_probe = open_ready(&mut app, doc("Behind"), 1);

        // A prompt queued while starting (`chat.queued.is_some()`) is kept.
        behind(&mut app).state = Some(State::Starting);
        let req = AssistantSend { prompt: "start work".into(), document: doc("Behind"), conversation: Some(ConversationParam::Dedicated) };
        let held = send(&mut app, &ctx, req).expect("held while starting");
        assert_eq!(held["status"], "waiting_for_agent", "{held}");
        assert!(behind(&mut app).queued.is_some());
        let kept = close(&mut app, AssistantClose { document: doc("Behind") }).expect_err("a startup-queued message");
        assert!(kept.contains("wait in that dedicated assistant"), "{kept}");
        assert!(app.docs.slot(1).unwrap().dedicated_chat, "dedicated assistant stays open");
        behind(&mut app).queued = None;

        // An attached file (`chat.files() > 0`) is also kept.
        behind(&mut app).attachments.push(super::super::attach::Attachment::imported("part.step".into()));
        let kept = close(&mut app, AssistantClose { document: doc("Behind") }).expect_err("an attached file");
        assert!(kept.contains("wait in that dedicated assistant"), "{kept}");
        assert!(app.docs.slot(1).unwrap().dedicated_chat, "dedicated assistant stays open");
        behind(&mut app).attachments.clear();

        // Closing while `State::Starting` reports `stopped: true`.
        let closed = close(&mut app, AssistantClose { document: doc("Behind") }).unwrap();
        assert_eq!((&closed["closed"], &closed["stopped"]), (&json!(true), &json!(true)), "{closed}");
        assert_eq!(closed["document_id"], closed["document"], "{closed}");
        assert!(!app.docs.slot(1).unwrap().dedicated_chat && behind(&mut app).backend.is_none());
    }

    /// `assistant.open` also refuses on the shown tab when Main has an active turn with no explicit
    /// `target_tab` (it falls back to the shown tab).
    #[test]
    fn open_refuses_shown_tab_when_main_turn_has_no_target_tab() {
        let (mut app, _probe, ctx) = fixture();
        app.preferences.agent_shared_session = true;
        app.session.doc_mut().name = "Shown".into();
        let _ = tab_behind(&mut app, "Behind", None);
        send_to(&mut app, &ctx, None, "busy").unwrap();
        let turn = app.agent_chat.turn.as_mut().expect("active turn");
        turn.target_tab = None;
        assert!(app.agent_chat.has_active_turn() && app.agent_chat.target_tab().is_none());

        let err = open(&mut app, AssistantOpen::default()).expect_err("Main works on the shown tab");
        assert!(err.contains("Main Assistant is working on that tab"), "{err}");
        assert_eq!(crate::agent_chat::dedicated_count(&app), 0);

        // A tab behind is not affected by Main's untargeted turn on the shown tab.
        let bg = open(&mut app, AssistantOpen { document: doc("Behind"), agent: None, model: None }).expect("behind tab may open");
        assert_eq!(bg["opened"], true, "{bg}");
        assert_eq!(crate::agent_chat::dedicated_count(&app), 1);
    }

    /// `assistant.open` refuses without changing anything: with a conversation per tab, for an unknown
    /// tab or agent, while Main works there, and on a design another dedicated assistant works on.
    #[test]
    fn open_refuses_where_a_dedicated_assistant_cannot_work() {
        let (mut app, _probe, ctx) = fixture();
        app.session.doc_mut().name = "Shown".into();
        let refused = |app: &mut SolveApp, q: AssistantOpen, says: &str| {
            let err = open(app, q).expect_err(says);
            assert!(err.contains(says), "{err}");
            assert_eq!(crate::agent_chat::dedicated_count(app), 0, "{says}");
        };
        refused(&mut app, AssistantOpen::default(), "already has an Assistant of its own");
        app.preferences.agent_shared_session = true;
        refused(&mut app, AssistantOpen { document: doc("Nothing"), agent: None, model: None }, "no Assistant tab matches");
        refused(&mut app, AssistantOpen { document: None, agent: Some("missing-agent".into()), model: None }, "unknown agent");
        send_to(&mut app, &ctx, None, "busy").unwrap();
        refused(&mut app, AssistantOpen::default(), "Main Assistant is working on that tab");
        app.preferences.ai_features = false;
        refused(&mut app, AssistantOpen::default(), "turned off");
    }

    #[test]
    fn list_reports_agents_models_and_owner_metadata() {
        let (mut app, _probe, _ctx) = fixture();
        app.preferences.agent_shared_session = true;
        app.session.doc_mut().name = "Shown".into();
        app.preferences.agents.push(agents::AgentConfig {
            id: "api-1".into(),
            name: "Local LLM".into(),
            kind: agents::Kind::Api,
            base_url: "http://127.0.0.1:11434/v1".into(),
            model: "qwen-small".into(),
            ..Default::default()
        });
        app.preferences.agent_models.insert("api-1".into(), "qwen-medium".into());
        app.preferences.agent_model_cache.insert(
            "api-1".into(),
            vec![
                agents::CachedAgentModel { id: "qwen-small".into(), name: "Qwen Small".into(), description: String::new() },
                agents::CachedAgentModel { id: "qwen-large".into(), name: "Qwen Large".into(), description: "Big".into() },
            ],
        );
        app.preferences.agent_visible_models.insert("api-1".into(), vec!["qwen-custom".into()]);
        app.agent_chat.agent_id = Some("api-1".into());
        app.agent_chat.model = "qwen-medium".into();
        app.agent_chat.models = vec![acp::ModelInfo { id: "qwen-medium".into(), name: "Qwen Medium".into(), description: String::new() }];

        let listed = list(&mut app).expect("list succeeds");
        let agents_arr = listed["agents"].as_array().expect("agents array");
        assert_eq!(agents_arr.len(), 1, "{listed}");
        let entry = &agents_arr[0];
        assert_eq!(entry["id"], "api-1");
        assert_eq!(entry["name"], "Local LLM");
        assert_eq!(entry["kind"], "api");
        assert_eq!(entry["available"], true);
        assert_eq!(entry["default_model"], "qwen-medium");
        assert_eq!(entry["custom_models_accepted"], true);
        let model_ids: Vec<&str> = entry["models"].as_array().unwrap().iter().filter_map(|m| m["id"].as_str()).collect();
        assert_eq!(model_ids, ["qwen-custom"], "non-empty agent_visible_models filters as allowlist: {entry}");

        // Without `agent_visible_models`, all cached and configured models are returned.
        app.preferences.agent_visible_models.remove("api-1");
        let listed_all = list(&mut app).expect("list all succeeds");
        let all_ids: Vec<&str> = listed_all["agents"][0]["models"].as_array().unwrap().iter().filter_map(|m| m["id"].as_str()).collect();
        assert!(all_ids.contains(&"qwen-small") && all_ids.contains(&"qwen-large") && all_ids.contains(&"qwen-medium"), "{listed_all}");

        let tab = &listed["tabs"][0];
        assert_eq!(tab["agent"], "api-1");
        assert_eq!(tab["model"], "qwen-medium");
        assert_eq!(tab["requested_model"], Value::Null);
        assert_eq!(tab["dedicated_chat"], false);
        assert_eq!(tab["dedicated_yielded_to_main"], false);
        assert_eq!(tab["active_owner"], "main");
        assert_eq!(tab["models"].as_array().map(Vec::len), Some(1));
    }

    #[test]
    fn open_and_reset_apply_requested_model_without_overwriting_global_prefs() {
        let (mut app, _main_probe, ctx) = fixture();
        app.preferences.agent_shared_session = true;
        app.session.doc_mut().name = "MainAsm".into();
        let _ = tab_behind(&mut app, "Child", None);
        app.preferences.agents.push(agents::AgentConfig { id: "agent-a".into(), name: "Agent A".into(), ..Default::default() });
        app.preferences.agents.push(agents::AgentConfig { id: "agent-b".into(), name: "Agent B".into(), ..Default::default() });
        app.preferences.agent_models.insert("agent-a".into(), "model-global".into());

        // Main active on MainAsm may still open a dedicated assistant on Child with agent + model.
        send_to(&mut app, &ctx, None, "main work").unwrap();
        let main_turn = app.agent_chat.active_turn();
        assert!(main_turn.is_some());

        // Invalid/whitespace model rejected before opening.
        for bad in ["", "   ", "bad model", "bad\nmodel"] {
            let err = super::open(
                &mut app,
                main_turn.as_ref(),
                AssistantOpen { document: doc("Child"), agent: Some("agent-a".into()), model: Some(bad.into()) },
            )
            .expect_err("bad model refused");
            assert!(err.contains("model"), "{bad:?}: {err}");
        }

        let opened = super::open(
            &mut app,
            main_turn.as_ref(),
            AssistantOpen { document: doc("Child"), agent: Some("agent-a".into()), model: Some("model-fast".into()) },
        )
        .expect("Main opens dedicated on Child");
        assert_eq!(opened["opened"], true, "{opened}");
        assert_eq!(opened["requested_model"], "model-fast", "{opened}");
        assert_eq!(app.preferences.agent_models.get("agent-a").map(String::as_str), Some("model-global"));

        // Attach a ready probe with models and verify `apply_saved_model_on` applies requested_model,
        // NOT the global preference, and leaves `preferences.agent_models` unchanged.
        let ded_probe = Probe::default();
        {
            let SolveApp { docs, preferences, .. } = &mut app;
            let chat = &mut docs.slot_mut(1).expect("child tab").agent_chat;
            chat.backend = Some(Box::new(ded_probe.clone()));
            chat.running_id = "agent-a".into();
            chat.state = Some(State::Ready);
            chat.models = vec![
                acp::ModelInfo { id: "model-global".into(), name: "Global".into(), description: String::new() },
                acp::ModelInfo { id: "model-fast".into(), name: "Fast".into(), description: String::new() },
                acp::ModelInfo { id: "model-ultra".into(), name: "Ultra".into(), description: String::new() },
            ];
            super::super::apply_saved_model_on(chat, preferences);
        }
        assert_eq!(behind(&mut app).model, "model-fast");
        assert_eq!(app.preferences.agent_models.get("agent-a").map(String::as_str), Some("model-global"));
        assert!(ded_probe.calls().iter().any(|c| c == "set_model: model-fast"), "{:?}", ded_probe.calls());

        // Re-opening idle dedicated tab with same agent and new model updates model (`opened: false`).
        let updated = super::open(
            &mut app,
            main_turn.as_ref(),
            AssistantOpen { document: doc("Child"), agent: Some("agent-a".into()), model: Some("model-ultra".into()) },
        )
        .expect("updates idle model");
        assert_eq!(updated["opened"], false, "{updated}");
        assert_eq!(updated["requested_model"], "model-ultra", "{updated}");
        assert_eq!(updated["model"], "model-ultra", "{updated}");
        assert_eq!(app.preferences.agent_models.get("agent-a").map(String::as_str), Some("model-global"));

        // Refuses changing model for different agent without reset.
        let diff_agent = super::open(
            &mut app,
            main_turn.as_ref(),
            AssistantOpen { document: doc("Child"), agent: Some("agent-b".into()), model: Some("model-fast".into()) },
        )
        .expect_err("different agent refused");
        assert!(diff_agent.contains("runs another agent"), "{diff_agent}");

        // Refuses updating model while config update is pending, without mutating `requested_model`.
        behind(&mut app).config_pending = true;
        let pending_err =
            super::open(&mut app, main_turn.as_ref(), AssistantOpen { document: doc("Child"), agent: None, model: Some("model-fast".into()) })
                .expect_err("config_pending model update refused");
        assert!(pending_err.contains("updating its configuration"), "{pending_err}");
        assert_eq!(behind(&mut app).requested_model.as_deref(), Some("model-ultra"));
        behind(&mut app).config_pending = false;

        // Refuses unlisted model when agent does not accept custom models, without mutating `requested_model`.
        behind(&mut app).models.clear();
        let unlisted_err =
            super::open(&mut app, main_turn.as_ref(), AssistantOpen { document: doc("Child"), agent: None, model: Some("not-listed".into()) })
                .expect_err("unlisted model refused when custom models unsupported");
        assert!(unlisted_err.contains("does not accept custom models"), "{unlisted_err}");
        assert_eq!(behind(&mut app).requested_model.as_deref(), Some("model-ultra"));

        // Refuses updating model while dedicated assistant is busy.
        behind(&mut app).state = Some(State::Busy);
        let busy_err =
            super::open(&mut app, main_turn.as_ref(), AssistantOpen { document: doc("Child"), agent: None, model: Some("model-fast".into()) })
                .expect_err("busy model update refused");
        assert!(busy_err.contains("busy"), "{busy_err}");

        // Invalid model on reset refused.
        let bad_rst = reset(
            &mut app,
            AssistantReset { document: doc("Child"), conversation: Some(ConversationParam::Dedicated), agent: None, model: Some("bad model".into()) },
        )
        .expect_err("bad reset model refused");
        assert!(bad_rst.contains("model"), "{bad_rst}");

        // Reset with new model sets requested_model without touching global prefs.
        let rst_model = reset(
            &mut app,
            AssistantReset {
                document: doc("Child"),
                conversation: Some(ConversationParam::Dedicated),
                agent: None,
                model: Some("model-fast".into()),
            },
        )
        .expect("reset with model");
        assert_eq!(rst_model["requested_model"], "model-fast", "{rst_model}");
        assert_eq!(app.preferences.agent_models.get("agent-a").map(String::as_str), Some("model-global"));

        // Reset switching agent with no model clears requested_model.
        let rst_agent = reset(
            &mut app,
            AssistantReset { document: doc("Child"), conversation: Some(ConversationParam::Dedicated), agent: Some("agent-b".into()), model: None },
        )
        .expect("reset switching agent");
        assert_eq!(rst_agent["agent"], "agent-b", "{rst_agent}");
        assert_eq!(rst_agent["requested_model"], Value::Null, "{rst_agent}");
    }

    #[test]
    fn dedicated_caller_refused_and_main_prevents_self_deadlock_and_waits_async() {
        let (mut app, _main_probe, ctx) = fixture();
        app.preferences.agent_shared_session = true;
        app.session.doc_mut().name = "MainAsm".into();
        let _ = tab_behind(&mut app, "Child", None);
        let ded_probe = open_ready(&mut app, doc("Child"), 1);

        // Start turns on both Main (on MainAsm) and Dedicated (on Child).
        send_to(&mut app, &ctx, None, "main orchestrate").unwrap();
        let main_turn = app.agent_chat.active_turn().expect("main turn");
        super::send(&mut app, &ctx, Some(&main_turn), AssistantSend { prompt: "child work".into(), document: doc("Child"), conversation: None })
            .expect("omitted conversation from Main defaults to Dedicated");
        assert_eq!(ded_probe.calls(), ["prompt: child work"]);
        let ded_turn = behind(&mut app).active_turn().expect("dedicated turn");
        assert!(!Arc::ptr_eq(&main_turn, &ded_turn), "dedicated turn keeps its own token");

        // Dedicated caller is strictly refused on every `assistant.*` method (anti-recursion).
        let (wait_req_ded, _) = ControlRequest::new("assistant.wait", json!({}));
        let mut wait_req_ded = wait_req_ded;
        wait_req_ded.chat_turn = Some(Arc::clone(&ded_turn));
        for err in [
            super::list(&mut app, Some(&ded_turn)).expect_err("ded list"),
            super::read(&mut app, Some(&ded_turn), AssistantRead { document: doc("Child"), ..Default::default() }).expect_err("ded read"),
            super::send(&mut app, &ctx, Some(&ded_turn), AssistantSend { prompt: "x".into(), document: doc("Child"), conversation: None })
                .expect_err("ded send"),
            super::stop(&mut app, Some(&ded_turn), AssistantStop { document: doc("Child"), conversation: None }).expect_err("ded stop"),
            super::reset(&mut app, Some(&ded_turn), AssistantReset { document: doc("Child"), conversation: None, agent: None, model: None })
                .expect_err("ded reset"),
            super::open(&mut app, Some(&ded_turn), AssistantOpen { document: doc("MainAsm"), agent: None, model: None }).expect_err("ded open"),
            super::switch(&mut app, Some(&ded_turn), AssistantSwitch { document: doc("Child"), conversation: ConversationParam::Main })
                .expect_err("ded switch"),
            super::close(&mut app, Some(&ded_turn), AssistantClose { document: doc("Child") }).expect_err("ded close"),
            super::wait(&mut app, &ctx, &wait_req_ded, empty_wait(), None).expect_err("ded wait"),
        ] {
            assert!(err.contains("not allowed in a dedicated tab assistant"), "{err}");
        }

        // Main caller is refused explicit `conversation: "main"` on send/read/wait/stop/reset.
        let (wait_req_main, _) = ControlRequest::new("assistant.wait", json!({}));
        let mut wait_req_main = wait_req_main;
        wait_req_main.chat_turn = Some(Arc::clone(&main_turn));
        for err in [
            super::read(&mut app, Some(&main_turn), AssistantRead { conversation: Some(ConversationParam::Main), ..Default::default() })
                .expect_err("main read self"),
            super::send(
                &mut app,
                &ctx,
                Some(&main_turn),
                AssistantSend { prompt: "loop".into(), document: None, conversation: Some(ConversationParam::Main) },
            )
            .expect_err("main send self"),
            super::stop(&mut app, Some(&main_turn), AssistantStop { document: None, conversation: Some(ConversationParam::Main) })
                .expect_err("main stop self"),
            super::reset(
                &mut app,
                Some(&main_turn),
                AssistantReset { document: None, conversation: Some(ConversationParam::Main), agent: None, model: None },
            )
            .expect_err("main reset self"),
            super::wait(&mut app, &ctx, &wait_req_main, AssistantWait { conversation: Some(ConversationParam::Main), ..empty_wait() }, None)
                .expect_err("main wait self"),
        ] {
            assert!(err.contains("cannot address `conversation: \"main\"`"), "{err}");
        }

        // Omitted conversation from Main on a tab without a dedicated assistant does NOT fall through to Main.
        let no_ded = super::read(&mut app, Some(&main_turn), AssistantRead { document: doc("MainAsm"), ..Default::default() })
            .expect_err("Main omitted conversation must target Dedicated");
        assert!(no_ded.contains("no dedicated assistant"), "{no_ded}");

        // Main can wait asynchronously on the busy dedicated tab while Main's own turn is active.
        let (w_req, w_rx) = ControlRequest::new("assistant.wait", json!({}));
        let mut w_req = w_req;
        w_req.chat_turn = Some(Arc::clone(&main_turn));
        let parked = super::wait(&mut app, &ctx, &w_req, AssistantWait { document: doc("Child"), timeout_ms: Some(10_000), ..empty_wait() }, None)
            .expect("main wait accepted");
        assert!(parked.is_none(), "wait parked asynchronously without blocking");
        assert!(w_rx.try_recv().is_err());

        behind(&mut app).state = Some(State::Ready);
        poll_waits(&mut app, &ctx);
        let done = w_rx.try_recv().expect("wait completed when dedicated settled");
        assert_eq!(done["ok"], true, "{done}");
        assert_eq!(done["result"]["running"], false, "{done}");

        // Per-tab mode refuses in-app callers at execution time.
        app.preferences.agent_shared_session = false;
        let per_tab_err = super::list(&mut app, Some(&main_turn)).expect_err("per-tab caller refused");
        assert!(per_tab_err.contains("not available in the agent chat"), "{per_tab_err}");
    }

    #[test]
    fn switch_yields_and_reacquires_lock_preserving_history_and_unlocking_parent_update_links() {
        let dir = scratch("switch-lock");
        let child_path = dir.join("child.solidcraft");
        let asm_path = dir.join("parent.solidcraft");

        let mut child_s = solidcraft_engine_app::session();
        child_s.doc_mut().name = "Child".into();
        child_s.execute("solid.box", &json!({"length": 10, "width": 10, "height": 10})).unwrap();
        child_s.execute("file.save_as", &json!({"path": &child_path})).unwrap();

        let mut asm_s = solidcraft_engine_app::session();
        asm_s.doc_mut().name = "ParentAsm".into();
        asm_s.execute("component.insert_design", &json!({"path": &child_path})).unwrap();
        asm_s.execute("file.save_as", &json!({"path": &asm_path})).unwrap();

        let (mut app, _main_probe, ctx) = fixture();
        app.preferences.agent_shared_session = true;
        app.session = asm_s;
        let asm_tab = app.docs.active_tab();
        crate::documents::open_tab_behind(&mut app, child_s).unwrap();
        let child_tab = app.docs.slot(1).unwrap().tab;

        let ded_probe = open_ready(&mut app, doc("Child"), 1);
        send(
            &mut app,
            &ctx,
            AssistantSend { prompt: "remember me".into(), document: doc("Child"), conversation: Some(ConversationParam::Dedicated) },
        )
        .unwrap();

        // While dedicated is Busy, switch to "main" is refused.
        let busy_err = switch(&mut app, AssistantSwitch { document: doc("Child"), conversation: ConversationParam::Main })
            .expect_err("busy dedicated refuses switch");
        assert!(busy_err.contains("busy"), "{busy_err}");

        // While Starting, switch to "main" is also refused.
        behind(&mut app).state = Some(State::Starting);
        assert!(switch(&mut app, AssistantSwitch { document: doc("Child"), conversation: ConversationParam::Main }).is_err());

        // While idle with in-flight chat_jobs, switch to "main" is also refused.
        behind(&mut app).state = Some(State::Ready);
        let ded_turn = behind(&mut app).active_turn();
        let (job_req, _job_rx) = ControlRequest::new("engine.execute", json!({"command": "solid.box"}));
        let mut job_req = job_req;
        job_req.chat_turn = ded_turn.clone();
        app.docs.slot_mut(1).unwrap().jobs.chat_jobs.held.push_back(job_req);
        assert!(switch(&mut app, AssistantSwitch { document: doc("Child"), conversation: ConversationParam::Main }).is_err());
        app.docs.slot_mut(1).unwrap().jobs.chat_jobs.held.clear();

        // Finish dedicated turn cleanly.
        if let Some(slot) = app.docs.slot_mut(1) {
            super::super::end_turn_on(&mut slot.agent_chat, &mut slot.session);
            slot.agent_chat.state = Some(State::Ready);
        }

        // Held approvals, unanswered permission prompts, queued startup prompts, and pending follow-ups
        // all block `assistant.switch` to `"main"`.
        let (held_req, _held_rx) = ControlRequest::new("engine.execute", json!({"command": "file.save"}));
        behind(&mut app).held.push(super::super::Held { id: 1, req: held_req, since: 0.0, review: None });
        assert!(switch(&mut app, AssistantSwitch { document: doc("Child"), conversation: ConversationParam::Main }).is_err());
        behind(&mut app).held.clear();

        behind(&mut app).items.push(Item::Permission { key: 9, title: "Allow?".into(), options: Vec::new(), answer: None, plan: None });
        assert!(switch(&mut app, AssistantSwitch { document: doc("Child"), conversation: ConversationParam::Main }).is_err());
        behind(&mut app).items.pop();

        behind(&mut app).queued = Some(("queued prompt".into(), false, None, Vec::new()));
        assert!(switch(&mut app, AssistantSwitch { document: doc("Child"), conversation: ConversationParam::Main }).is_err());
        behind(&mut app).queued = None;

        behind(&mut app).pending.push(Pending {
            text: "pending".into(),
            image: false,
            context: Chips::default(),
            files: Vec::new(),
            quotes: Vec::new(),
        });
        assert!(switch(&mut app, AssistantSwitch { document: doc("Child"), conversation: ConversationParam::Main }).is_err());
        behind(&mut app).pending.clear();

        // Before yielding: Main is write-locked on Child AND on `component.update_links` in ParentAsm.
        let lock_ctx = super::super::LockContext::from_app(&app, asm_tab, &app.session, None);
        let (upd_req, _upd_rx) = ControlRequest::new("engine.execute", json!({"command": "component.update_links", "params": {}}));
        assert!(super::super::check_main_write_lock(&lock_ctx, &app.agent_chat, &mut app.session, &upd_req).is_some());
        let bg_lock = super::super::background_lock_info(&app);
        assert!(super::super::check_background_slot_lock(&bg_lock, app.docs.slot(1).unwrap(), true).is_some());

        // Yield Child to Main without closing Dedicated.
        let yielded = switch(&mut app, AssistantSwitch { document: doc("Child"), conversation: ConversationParam::Main }).expect("yields");
        assert_eq!(yielded["switched"], true, "{yielded}");
        assert_eq!(yielded["dedicated_chat"], true, "{yielded}");
        assert_eq!(yielded["dedicated_yielded_to_main"], true, "{yielded}");
        assert_eq!(yielded["active_owner"], "main", "{yielded}");
        assert!(behind(&mut app).backend.is_some(), "backend preserved across yield");
        assert!(behind(&mut app).items.iter().any(|i| matches!(i, Item::User { text, .. } if text == "remember me")), "history preserved");

        // Write locks are now released for Main (including `component.update_links` on ParentAsm).
        let lock_ctx = super::super::LockContext::from_app(&app, asm_tab, &app.session, None);
        assert!(super::super::check_main_write_lock(&lock_ctx, &app.agent_chat, &mut app.session, &upd_req).is_none());
        let bg_lock = super::super::background_lock_info(&app);
        assert!(super::super::check_background_slot_lock(&bg_lock, app.docs.slot(1).unwrap(), true).is_none());

        // Overlap conflict reservation still holds while yielded.
        let conflict = open(&mut app, AssistantOpen { document: doc("ParentAsm"), agent: None, model: None })
            .expect_err("cannot open parent dedicated while child dedicated is yielded");
        assert!(conflict.contains("already has a dedicated assistant"), "{conflict}");

        // Switching to the yielded tab preserves yielded state and keeps Main view shown.
        crate::documents::switch(&mut app, 1);
        assert!(app.docs.active_dedicated_chat && app.docs.active_dedicated_yielded_to_main);
        assert!(!app.docs.viewing_dedicated);
        assert_eq!(app.docs.current_tab(), child_tab);

        // Switching back to "dedicated" (bridge or UI) while Main is working on Child is refused.
        send_to(&mut app, &ctx, None, "main editing child").unwrap();
        let blocked = switch(&mut app, AssistantSwitch { document: doc("Child"), conversation: ConversationParam::Dedicated })
            .expect_err("refused while Main works on Child");
        assert!(blocked.contains("Main Assistant is working on that tab"), "{blocked}");
        super::super::switch_chat_view(&mut app, true);
        assert!(app.docs.active_dedicated_yielded_to_main && !app.docs.viewing_dedicated, "UI switch refused while Main works on tab");
        assert!(app.status.as_ref().is_some_and(|(_, _, is_err)| *is_err));
        super::super::end_turn(&mut app);
        app.agent_chat.state = Some(State::Ready);

        // UI `switch_chat_view(app, true)` clears the yield flag and re-acquires the write lock.
        super::super::switch_chat_view(&mut app, true);
        assert!(!app.docs.active_dedicated_yielded_to_main && app.docs.viewing_dedicated);
        let yielded_ui = switch(&mut app, AssistantSwitch { document: doc("Child"), conversation: ConversationParam::Main }).unwrap();
        assert_eq!(yielded_ui["dedicated_yielded_to_main"], true);

        // Defense-in-depth: tool calls and approvals on a yielded dedicated turn are refused.
        let active_tab = app.docs.current_tab();
        let (yielded_req, _yielded_rx) = ControlRequest::new("engine.execute", json!({"command": "solid.box"}));
        let mut yielded_req = yielded_req;
        let (fake_turn, saved_backend) = {
            let SolveApp { docs, session, .. } = &mut app;
            let d = docs.active_tab_dedicated_chat.as_deref_mut().expect("parked dedicated");
            let saved = d.backend.take();
            super::super::start_turn_with_on(d, session, Some(active_tab), "fake".into(), false, None, Vec::new(), None, None);
            (d.active_turn().expect("fake turn"), saved)
        };
        yielded_req.chat_turn = Some(fake_turn);
        assert!(super::super::refuse_dedicated_locked_request(&mut app, &yielded_req).is_some_and(|e| e.contains("yielded its tab to Main")));
        let y_ctx = super::super::LockContext::from_app(&app, active_tab, &app.session, Some(active_tab));
        assert!(
            super::super::check_dedicated_confinement(&y_ctx, &app.session, &Default::default(), &yielded_req)
                .is_some_and(|e| e.contains("yielded its tab to Main"))
        );
        if let Some(d) = app.docs.active_tab_dedicated_chat.as_deref_mut() {
            d.turn = None;
            d.state = Some(State::Ready);
            d.backend = saved_backend;
        }
        app.agent_chat.dedicated = true;
        let (ap_req, _ap_rx) = ControlRequest::new("engine.execute", json!({"command": "file.save"}));
        app.agent_chat.held.push(super::super::Held { id: 42, req: ap_req, since: 0.0, review: None });
        super::super::approve_with(&mut app, 42, true, "test");
        assert_eq!(app.agent_chat.held.len(), 1, "approval stays held while yielded");
        app.agent_chat.held.clear();
        app.agent_chat.dedicated = false;

        // Switching back to "dedicated" restores write lock and sets `viewing_dedicated = true` on active tab.
        let restored = switch(&mut app, AssistantSwitch { document: doc("Child"), conversation: ConversationParam::Dedicated }).expect("re-acquires");
        assert_eq!(restored["dedicated_yielded_to_main"], false, "{restored}");
        assert_eq!(restored["active_owner"], "dedicated", "{restored}");
        assert!(app.docs.viewing_dedicated);

        // Yield active tab back to Main (switches view to Main), switch tabs, then verify `assistant.send`
        // to yielded dedicated automatically re-acquires the write lock.
        let yielded2 = switch(&mut app, AssistantSwitch { document: doc("Child"), conversation: ConversationParam::Main }).unwrap();
        assert_eq!(yielded2["dedicated_yielded_to_main"], true);
        assert!(!app.docs.viewing_dedicated);
        crate::documents::switch(&mut app, 0);
        assert!(app.docs.slot(1).unwrap().dedicated_yielded_to_main);
        let sent_reacquire =
            send(&mut app, &ctx, AssistantSend { prompt: "resume".into(), document: doc("Child"), conversation: Some(ConversationParam::Dedicated) })
                .unwrap();
        assert_eq!(sent_reacquire["dedicated_yielded_to_main"], false, "{sent_reacquire}");
        assert_eq!(sent_reacquire["active_owner"], "dedicated", "{sent_reacquire}");
        assert_eq!(ded_probe.calls(), ["prompt: remember me", "prompt: resume"]);

        // `assistant.close` works both when yielded and unyielded.
        if let Some(slot) = app.docs.slot_mut(1) {
            super::super::end_turn_on(&mut slot.agent_chat, &mut slot.session);
            slot.agent_chat.state = Some(State::Ready);
        }
        switch(&mut app, AssistantSwitch { document: doc("Child"), conversation: ConversationParam::Main }).unwrap();
        let closed = close(&mut app, AssistantClose { document: doc("Child") }).expect("close works while yielded");
        assert_eq!(closed["closed"], true, "{closed}");
        assert!(!app.docs.slot(1).unwrap().dedicated_chat && !app.docs.slot(1).unwrap().dedicated_yielded_to_main);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn pump_tools_exposes_orchestrator_only_to_main_in_shared_mode_and_bypasses_write_lock() {
        let (mut app, _main_probe, _ctx) = fixture();
        app.preferences.agent_shared_session = true;
        app.session.doc_mut().name = "MainAsm".into();
        let _ = tab_behind(&mut app, "Child", None);
        let _ded_probe = open_ready(&mut app, doc("Child"), 1);

        let (main_tx, main_rx) = std::sync::mpsc::channel();
        app.agent_chat.tools_rx = Some(main_rx);
        app.agent_chat.state = Some(State::Busy);
        super::super::start_turn(&mut app, "orchestrate".into(), false, None, Vec::new());

        // Main in shared-session mode gets `in_app_assistant: false` so ASSISTANT_TOOLS are listed.
        let (opt_req, opt_rx) = ControlRequest::new("mcp.options", json!({}));
        main_tx.send(opt_req).unwrap();
        // Main calling `assistant.open` on a dedicated-locked tab bypasses `check_main_write_lock`,
        // counts as a mutating turn change, and routes to `document_routed_held`.
        let (open_req, open_rx) = ControlRequest::new("assistant.open", json!({"document": "Child"}));
        main_tx.send(open_req).unwrap();
        let mut bg_held = std::collections::VecDeque::new();
        let mut fg_held = std::collections::VecDeque::new();
        let mut doc_held = std::collections::VecDeque::new();
        let lock_ctx = super::super::LockContext::from_app(&app, app.docs.current_tab(), &app.session, None);
        super::super::pump_tools_for(
            &mut app.agent_chat,
            &mut app.session,
            &app.preferences,
            &app.policy,
            &mut bg_held,
            Some(&mut fg_held),
            Some(&mut doc_held),
            false,
            Some(&lock_ctx),
        );
        let opt_reply = opt_rx.try_recv().unwrap();
        assert_eq!(opt_reply["result"]["in_app_assistant"], false, "{opt_reply}");
        assert!(open_rx.try_recv().is_err(), "orchestrator request forwarded, not refused");
        assert_eq!(doc_held.len(), 1, "routed to foreground document queue");
        assert!(bg_held.is_empty());
        assert_eq!(app.agent_chat.turn.as_ref().map(|t| t.changes), Some(1));

        // Plan mode refuses mutating `assistant.*` while read-only `assistant.list`/`assistant.read` still run.
        doc_held.clear();
        app.agent_chat.mode = "plan".into();
        let (send_req, send_rx) = ControlRequest::new("assistant.send", json!({"document": "Child", "prompt": "go"}));
        let (open_req, open_rx) = ControlRequest::new("assistant.open", json!({"document": "Child"}));
        let (list_req, list_rx) = ControlRequest::new("assistant.list", json!({}));
        main_tx.send(send_req).unwrap();
        main_tx.send(open_req).unwrap();
        main_tx.send(list_req).unwrap();
        super::super::pump_tools_for(
            &mut app.agent_chat,
            &mut app.session,
            &app.preferences,
            &app.policy,
            &mut bg_held,
            Some(&mut fg_held),
            Some(&mut doc_held),
            false,
            Some(&lock_ctx),
        );
        assert!(send_rx.try_recv().unwrap()["error"].as_str().is_some_and(|e| e.contains("plan mode")));
        assert!(open_rx.try_recv().unwrap()["error"].as_str().is_some_and(|e| e.contains("plan mode")));
        assert!(list_rx.try_recv().is_err(), "read-only assistant.list allowed in plan mode");
        assert_eq!(doc_held.len(), 1);
        app.agent_chat.mode.clear();

        // Ask mode holds mutating `assistant.*` for approval while read-only `assistant.read` runs immediately.
        doc_held.clear();
        app.preferences.ai_permissions = agents::Mode::Ask;
        let (send_req, send_rx) = ControlRequest::new("assistant.send", json!({"document": "Child", "prompt": "go"}));
        let (read_req, read_rx) = ControlRequest::new("assistant.read", json!({"document": "Child"}));
        main_tx.send(send_req).unwrap();
        main_tx.send(read_req).unwrap();
        super::super::pump_tools_for(
            &mut app.agent_chat,
            &mut app.session,
            &app.preferences,
            &app.policy,
            &mut bg_held,
            Some(&mut fg_held),
            Some(&mut doc_held),
            false,
            Some(&lock_ctx),
        );
        assert!(send_rx.try_recv().is_err());
        assert_eq!(app.agent_chat.held.len(), 1, "mutating assistant.send held in Ask mode");
        assert!(read_rx.try_recv().is_err());
        assert_eq!(doc_held.len(), 1, "read-only assistant.read forwarded in Ask mode");
        app.agent_chat.held.clear();
        app.preferences.ai_permissions = agents::Mode::Edits;

        // Turn changes limit applies to mutating `assistant.*` while read-only `assistant.list` still runs.
        doc_held.clear();
        app.preferences.agent_chat_turn_limit = 1;
        let (send_req, send_rx) = ControlRequest::new("assistant.send", json!({"document": "Child", "prompt": "over limit"}));
        let (list_req, list_rx) = ControlRequest::new("assistant.list", json!({}));
        main_tx.send(send_req).unwrap();
        main_tx.send(list_req).unwrap();
        super::super::pump_tools_for(
            &mut app.agent_chat,
            &mut app.session,
            &app.preferences,
            &app.policy,
            &mut bg_held,
            Some(&mut fg_held),
            Some(&mut doc_held),
            false,
            Some(&lock_ctx),
        );
        assert!(send_rx.try_recv().unwrap()["error"].as_str().is_some_and(|e| e.contains("limit of 1 changes")));
        assert!(list_rx.try_recv().is_err());
        assert_eq!(doc_held.len(), 1);
        app.preferences.agent_chat_turn_limit = 0;

        // In per-tab mode, Main gets `in_app_assistant: true` and `assistant.*` is refused.
        app.preferences.agent_shared_session = false;
        let (opt_req, opt_rx) = ControlRequest::new("mcp.options", json!({}));
        main_tx.send(opt_req).unwrap();
        let (list_req, list_rx) = ControlRequest::new("assistant.list", json!({}));
        main_tx.send(list_req).unwrap();
        super::super::pump_tools_for(&mut app.agent_chat, &mut app.session, &app.preferences, &app.policy, &mut bg_held, None, None, true, None);
        assert_eq!(opt_rx.try_recv().unwrap()["result"]["in_app_assistant"], true);
        assert_eq!(list_rx.try_recv().unwrap()["ok"], false);

        // Dedicated assistant always gets `in_app_assistant: true` and confinement refusal on `assistant.*`.
        app.preferences.agent_shared_session = true;
        let (ded_tx, ded_rx) = std::sync::mpsc::channel();
        {
            let SolveApp { docs, session, .. } = &mut app;
            let ded = &mut docs.slot_mut(1).expect("child tab").agent_chat;
            ded.tools_rx = Some(ded_tx);
            ded.state = Some(State::Busy);
            super::super::start_turn_with_on(ded, session, Some(1), "child".into(), false, None, Vec::new(), None, None);
        }
        let (opt_req, opt_rx) = ControlRequest::new("mcp.options", json!({}));
        ded_tx.send(opt_req).unwrap();
        let (list_req, list_rx) = ControlRequest::new("assistant.list", json!({}));
        ded_tx.send(list_req).unwrap();
        {
            let SolveApp { docs, session, preferences, policy, .. } = &mut app;
            let ded = &mut docs.slot_mut(1).expect("child tab").agent_chat;
            super::super::pump_tools_for(ded, session, preferences, policy, &mut bg_held, None, None, false, None);
        }
        assert_eq!(opt_rx.try_recv().unwrap()["result"]["in_app_assistant"], true);
        let refused = list_rx.try_recv().unwrap();
        assert_eq!(refused["ok"], false, "{refused}");
        assert!(refused["error"].as_str().is_some_and(|e| e.contains("not allowed in a dedicated tab assistant")), "{refused}");
    }

    #[test]
    fn wait_many_reserves_model_key_for_model_summary() {
        let (mut app, _probe, ctx) = fixture();
        app.session.doc_mut().name = "Alpha".into();
        app.agent_chat.model = "llm-secret".into();
        let _ = tab_behind(&mut app, "Beta", None);
        behind(&mut app).model = "llm-beta".into();
        let docs = Some(vec![IdOrName::Name("Alpha".into()), IdOrName::Name("Beta".into())]);

        let (res, _) = wait_req(&mut app, &ctx, AssistantWait { documents: docs.clone(), timeout_ms: Some(0), ..empty_wait() });
        let without = res.unwrap().unwrap();
        for row in without["tabs"].as_array().unwrap() {
            assert!(row.get("model").is_none(), "no `model` key without include_model_summary: {row}");
        }

        let (res, _) = wait_req(&mut app, &ctx, AssistantWait { documents: docs, include_model_summary: true, timeout_ms: Some(0), ..empty_wait() });
        let with = res.unwrap().unwrap();
        for row in with["tabs"].as_array().unwrap() {
            assert!(row["model"].is_object(), "CAD model summary object when requested: {row}");
            assert!(row["model"].get("document_revision").is_some(), "{row}");
        }
    }

    #[test]
    fn requested_model_refusal_clears_override_and_skips_global_caches() {
        let (mut app, _probe, _ctx) = fixture();
        app.preferences.agent_models.insert("api-1".into(), "global-model".into());
        app.agent_chat.running_id = "api-1".into();
        app.agent_chat.running_endpoint = "http://127.0.0.1:11434/v1".into();
        app.agent_chat.models = vec![acp::ModelInfo { id: "global-model".into(), name: "Global".into(), description: String::new() }];
        app.agent_chat.requested_model = Some("typo-model".into());

        // Sending an unlisted requested_model override must NOT pollute `models_cache` or `agent_model_cache`.
        super::super::send_model_on(&mut app.agent_chat, &mut app.preferences, "typo-model");
        assert!(app.agent_chat.models_cache.is_empty(), "endpoint models_cache must stay clean");
        assert!(app.preferences.agent_model_cache.is_empty(), "global agent_model_cache must stay clean");
        assert_eq!(app.preferences.agent_models.get("api-1").map(String::as_str), Some("global-model"));

        // `Event::ModelRejected` clears `requested_model` when it matches the rejected model id.
        app.agent_chat.model = "typo-model".into();
        app.agent_chat.on_event(Event::ModelRejected("unknown model".into()));
        assert_eq!(app.agent_chat.requested_model, None);

        // `Event::ConfigOptionFinished { result: Err(..) }` also clears matching `requested_model`.
        app.agent_chat.requested_model = Some("bad-acp".into());
        app.agent_chat.typed_model = Some("bad-acp".into());
        app.agent_chat.on_event(Event::ConfigOptionFinished { id: "model".into(), result: Err("rejected".into()) });
        assert_eq!(app.agent_chat.requested_model, None);
    }

    #[test]
    fn main_requires_document_and_can_open_switch_when_no_main_commands_pending_on_tab() {
        let (mut app, _probe, ctx) = fixture();
        app.preferences.agent_shared_session = true;
        app.session.doc_mut().name = "Shown".into();
        let shown_tab = app.docs.current_tab();

        send_to(&mut app, &ctx, None, "main active on Shown").unwrap();
        let main_turn = app.agent_chat.active_turn().expect("main turn");

        for (label, res) in [
            ("send", super::send(&mut app, &ctx, Some(&main_turn), AssistantSend { prompt: "x".into(), document: None, conversation: None })),
            ("stop", super::stop(&mut app, Some(&main_turn), AssistantStop { document: None, conversation: None })),
            (
                "reset",
                super::reset(&mut app, Some(&main_turn), AssistantReset { document: None, conversation: None, agent: None, model: None }),
            ),
            ("open", super::open(&mut app, Some(&main_turn), AssistantOpen { document: None, agent: None, model: None })),
            ("switch", super::switch(&mut app, Some(&main_turn), AssistantSwitch { document: None, conversation: ConversationParam::Dedicated })),
            ("close", super::close(&mut app, Some(&main_turn), AssistantClose { document: None })),
        ] {
            let err = res.expect_err(&format!("{label} without document must fail for Main"));
            assert!(err.contains("`document`"), "{label}: {err}");
        }

        // While Main's own turn is active on `Shown` with a queued command in `chat_jobs.held`,
        // `assistant.open` on `Shown` is still refused.
        let (mut held_req, _held_rx) = ControlRequest::new("engine.execute", json!({"command": "solid.box"}));
        held_req.chat_turn = Some(Arc::clone(&main_turn));
        app.chat_jobs.held.push_back(held_req);
        let busy_err = super::open(&mut app, Some(&main_turn), AssistantOpen { document: doc("Shown"), agent: None, model: None })
            .expect_err("pending Main command blocks open");
        assert!(busy_err.contains("Main Assistant is working"), "{busy_err}");
        app.chat_jobs.held.clear();

        // Once Main has no queued or running CAD commands on `Shown`, Main can open Dedicated on `Shown`
        // and switch back and forth within `with_tool_request` leaving `active_tool_turn` empty everywhere.
        let opened = super::open(&mut app, Some(&main_turn), AssistantOpen { document: doc("Shown"), agent: None, model: None })
            .expect("Main opens Dedicated on active tab when idle of CAD commands");
        assert_eq!(opened["opened"], true, "{opened}");
        assert_eq!(app.docs.current_tab(), shown_tab);
        if let Some(d) = app.docs.active_tab_dedicated_chat.as_deref_mut() {
            d.backend = Some(Box::new(Probe::default()));
            d.state = Some(State::Ready);
        }

        // Switch Main -> Dedicated through `with_tool_request` and verify `active_tool_turn` clears on both.
        super::super::with_tool_request(&mut app, Some(&main_turn), |app| {
            super::switch(app, Some(&main_turn), AssistantSwitch { document: doc("Shown"), conversation: ConversationParam::Dedicated })
        })
        .expect("switch to dedicated");
        assert!(app.docs.viewing_dedicated);
        assert!(app.agent_chat.active_tool_turn.is_none(), "displayed Dedicated active_tool_turn cleared");
        assert!(app.docs.shared_agent_chat.as_ref().is_some_and(|m| m.active_tool_turn.is_none()), "parked Main active_tool_turn cleared");

        // Switch Dedicated -> Main through `with_tool_request` and verify `active_tool_turn` clears on both.
        super::super::with_tool_request(&mut app, Some(&main_turn), |app| {
            super::switch(app, Some(&main_turn), AssistantSwitch { document: doc("Shown"), conversation: ConversationParam::Main })
        })
        .expect("switch back to main");
        assert!(!app.docs.viewing_dedicated);
        assert!(app.agent_chat.active_tool_turn.is_none(), "displayed Main active_tool_turn cleared");
        assert!(
            app.docs.active_tab_dedicated_chat.as_ref().is_some_and(|d| d.active_tool_turn.is_none()),
            "parked Dedicated active_tool_turn cleared"
        );
    }
}
